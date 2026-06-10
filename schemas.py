from pydantic import BaseModel
from typing import List, Optional

class DummyResponse(BaseModel):
	ids: List[int] = []
	embeddings: Optional[List[Embeddings]]
	documents: Optional[List[Documents]]
	metadata: Optional[List[List[Metadata]]]