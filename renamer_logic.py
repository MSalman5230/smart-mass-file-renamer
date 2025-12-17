import os
import math
import ollama
from pathlib import Path
from typing import List, Tuple, Dict, Optional

class RenamerLogic:
    def __init__(self, base_url: str = "http://localhost:11434"):
        self.base_url = base_url
        self.client =  ollama.Client(host=base_url)

    def get_files(self, directory: str) -> List[str]:
        """List all files in the directory (excluding hidden/system files)."""
        files = []
        if not os.path.exists(directory):
            return []
        
        for entry in os.scandir(directory):
            if entry.is_file() and not entry.name.startswith('.'):
                files.append(entry.name)
        return files

    def generate_new_names(self, files: List[str], prompt: str, batch_size: int = 10, model: str = "gemma3") -> Dict[str, str]:
        """
        Generate new names for files in batches using the LLM with structured JSON output (Pydantic).
        Returns a dictionary mapping original_name -> new_name.
        """
        from pydantic import BaseModel
        import json

        class RenameItem(BaseModel):
            original_name: str
            new_name: str

        class RenameList(BaseModel):
            files: List[RenameItem]

        rename_map = {}
        total_batches = math.ceil(len(files) / batch_size)
        
        system_instruction = (
            "You are a file renaming assistant. "
            "You will receive a list of filenames and a user instruction. "
            "You must return a JSON object containing a list of file rename items. "
            "Each item must have 'original_name' (from the input list) and 'new_name' (the proposed name). "
            "If a file should not change, 'new_name' should be the same as 'original_name'."
        )

        for i in range(total_batches):
            batch_files = files[i * batch_size : (i + 1) * batch_size]
            
            user_content = f"Instruction: {prompt}\n\nFiles:\n" + "\n".join(batch_files)
            
            try:
                response = self.client.chat(
                    model=model,
                    messages=[
                        {"role": "system", "content": system_instruction},
                        {"role": "user", "content": user_content}
                    ],
                    format=RenameList.model_json_schema()
                )
                print(response) 
                content = response['message']['content']
                
                try:
                    # Validate and parse using Pydantic
                    parsed_response = RenameList.model_validate_json(content)
                    
                    # Process response items
                    for item in parsed_response.files:
                        if item.original_name in batch_files:
                            rename_map[item.original_name] = item.new_name
                        else:
                            print(f"Warning: LLM returned original_name '{item.original_name}' not in batch.")
                    
                    # Ensure all files in batch are in map (fallback for missing items)
                    for f in batch_files:
                        if f not in rename_map:
                            rename_map[f] = f

                except Exception as e:
                    print(f"JSON Validation Error in batch {i}: {e}")
                    # Fallback on error: keep original names for this batch
                    for f in batch_files:
                        rename_map[f] = f

            except Exception as e:
                print(f"Error processing batch {i}: {e}")
                # Fallback on error: keep original names for this batch
                for f in batch_files:
                    rename_map[f] = f
                    
        return rename_map

    def rename_files(self, directory: str, mapping: Dict[str, str]) -> List[Tuple[str, str, str]]:
        """
        Rename files based on the mapping.
        Returns a list of results: (original, new, status_message)
        """
        results = []
        for original, new in mapping.items():
            if original == new:
                results.append((original, new, "Skipped (No change)"))
                continue
                
            old_path = os.path.join(directory, original)
            new_path = os.path.join(directory, new)
            
            try:
                if os.path.exists(new_path):
                    results.append((original, new, "Error: Destination exists"))
                else:
                    os.rename(old_path, new_path)
                    results.append((original, new, "Success"))
            except Exception as e:
                results.append((original, new, f"Error: {str(e)}"))
                
        return results
