import re

class CompressionEngine:
    def compress(self, prompt: str) -> str:
        """
        Removes redundancy, collapses repeated constraints, and reduces token bloat
        while preserving semantic integrity.
        """
        # Remove consecutive duplicate blank lines
        compressed = re.sub(r'\n{3,}', '\n\n', prompt)
        
        # Remove empty bullets
        compressed = re.sub(r'-\s*\n', '', compressed)
        
        # Strip trailing whitespaces
        compressed = '\n'.join([line.rstrip() for line in compressed.split('\n')])
        
        return compressed.strip()
