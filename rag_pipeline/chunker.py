from typing import List, Dict, Any

class MarkdownChunker:
    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 100):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_documents(self, documents: List[Dict[str, str]]) -> List[Dict[str, Any]]:
        """
        Chunks the 'markdown' text for each document.
        Keeps track of metadata: 'url', 'title', 'chunk_index'.
        Returns a list of chunk dicts:
        {
            "id": "doc_url_chunk_0",
            "text": "chunk text content...",
            "metadata": {"url": "...", "title": "...", "chunk_index": 0}
        }
        """
        chunks = []
        for doc in documents:
            url = doc.get("url", "")
            title = doc.get("title", "")
            text = doc.get("markdown", "")
            
            if not text:
                continue
                
            paragraphs = text.split("\n\n")
            current_chunk = []
            current_length = 0
            chunk_index = 0
            
            for para in paragraphs:
                para = para.strip()
                if not para:
                    continue
                    
                # If a single paragraph is larger than chunk_size, split it into smaller pieces
                if len(para) > self.chunk_size:
                    # Flush the current chunk first if any exists
                    if current_chunk:
                        chunk_text = "\n\n".join(current_chunk)
                        chunks.append({
                            "id": f"{url}_chunk_{chunk_index}",
                            "text": chunk_text,
                            "metadata": {"url": url, "title": title, "chunk_index": chunk_index}
                        })
                        chunk_index += 1
                        current_chunk = []
                        current_length = 0
                        
                    # Split massive paragraph by words to stay under limits
                    words = para.split(" ")
                    sub_chunk = []
                    sub_length = 0
                    for word in words:
                        if sub_length + len(word) + 1 > self.chunk_size:
                            chunk_text = " ".join(sub_chunk)
                            chunks.append({
                                "id": f"{url}_chunk_{chunk_index}",
                                "text": chunk_text,
                                "metadata": {"url": url, "title": title, "chunk_index": chunk_index}
                            })
                            chunk_index += 1
                            # Retain overlap (last 10 words or so)
                            overlap_words = sub_chunk[-10:] if len(sub_chunk) > 10 else sub_chunk
                            sub_chunk = list(overlap_words)
                            sub_length = sum(len(w) + 1 for w in sub_chunk)
                            
                        sub_chunk.append(word)
                        sub_length += len(word) + 1
                    
                    if sub_chunk:
                        chunk_text = " ".join(sub_chunk)
                        chunks.append({
                            "id": f"{url}_chunk_{chunk_index}",
                            "text": chunk_text,
                            "metadata": {"url": url, "title": title, "chunk_index": chunk_index}
                        })
                        chunk_index += 1
                    continue
                
                # Normal paragraph grouping
                if current_length + len(para) + 2 > self.chunk_size:
                    # Save current chunk
                    chunk_text = "\n\n".join(current_chunk)
                    chunks.append({
                        "id": f"{url}_chunk_{chunk_index}",
                        "text": chunk_text,
                        "metadata": {"url": url, "title": title, "chunk_index": chunk_index}
                    })
                    chunk_index += 1
                    
                    # Retain overlap: keep the last paragraph if it fits within chunk_overlap limit
                    last_para = current_chunk[-1] if current_chunk else ""
                    if last_para and len(last_para) < self.chunk_overlap:
                        current_chunk = [last_para, para]
                        current_length = len(last_para) + len(para) + 2
                    else:
                        current_chunk = [para]
                        current_length = len(para)
                else:
                    current_chunk.append(para)
                    current_length += len(para) + 2
                    
            if current_chunk:
                chunk_text = "\n\n".join(current_chunk)
                chunks.append({
                    "id": f"{url}_chunk_{chunk_index}",
                    "text": chunk_text,
                    "metadata": {"url": url, "title": title, "chunk_index": chunk_index}
                })
                
        return chunks
