import os

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# here we are loading the api keys

# Define source folder

def load_pdfs(pdf_folder):

    documents = []
    pdf_files = [f for f in os.listdir(pdf_folder) if f.endswith('.pdf')]

    if not pdf_files:
        print("No pdf's were loaded, please check")
        return []

    for filename in pdf_files:
        filepath = os.path.join(pdf_folder, filename)
        print(f"FileName: {filename}")
        loader = PyPDFLoader(filepath)
        pages = loader.load()
        
        # each page, meta data being created so we can tag the source
        for page in pages:
            page.metadata['source_file'] = filename
        
        documents.extend(pages)

        print(f"    -{len(pages)} pages loaded")

    print(f"\nTotal pages loaded: {len(documents)}")
        #print(f"\nSample text from first page:")
    print(documents[0].page_content[:500])

    return documents
        


#SOURCE_DIR = "sourcefiles"

# Load all PDFs

def chunk_documents(documents):
        
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )

    chunks = splitter.split_documents(documents)

    print(f"Total chunks created: {len(chunks)}")
    return chunks
    #print(f"Average chunk size: {sum(len(c.page_content) for c in chunks)//len(chunks)} characters")
    #print(f"\nSample chunk:")
    #print(chunks[0].page_content[:300])
    #print(f"\nChunk metadata: {chunks[0].metadata}")