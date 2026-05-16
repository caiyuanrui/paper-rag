from paper_rag.retriever.retriever import Retriever

query = "What is the scaling laws of model parameters?"

retriever = Retriever()
chunks = retriever.retrieve(query)

for i, c in enumerate(chunks, 1):
    print(f"============== Chunk {i} ==============")
    context = (
        f"[{c.paper.source_file} | {c.section_title} | p.{c.page_number}]\n{c.content}"
    )
    print(context[:200])
