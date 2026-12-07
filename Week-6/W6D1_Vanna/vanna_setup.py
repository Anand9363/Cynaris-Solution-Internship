
# vanna_setup.py

import os

from dotenv import load_dotenv

from vanna.ollama import Ollama
from vanna.chromadb import ChromaDB_VectorStore

load_dotenv()


# Combine ChromaDB and Ollama
class MyVanna(ChromaDB_VectorStore, Ollama):

    def __init__(self, config=None):

        ChromaDB_VectorStore.__init__(
            self,
            config=config
        )

        Ollama.__init__(
            self,
            config=config
        )


def get_vanna():

    config = {
        "model": os.getenv("OLLAMA_MODEL", "llama3.2"),
        "path": os.getenv("CHROMA_PATH", "./chroma_db"),
        "embedding_model": "nomic-embed-text"
    }

    vn = MyVanna(config=config)

    # Connect to MySQL
    vn.connect_to_mysql(
        host=os.getenv("MYSQL_HOST"),
        dbname=os.getenv("MYSQL_DATABASE"),
        user=os.getenv("MYSQL_USER"),
        password=os.getenv("MYSQL_PASSWORD"),
        port=int(os.getenv("MYSQL_PORT", 3306))
    )

    return vn


if __name__ == "__main__":

    vn = get_vanna()

    print("Vanna connected successfully!")

    result = vn.run_sql(
        "SELECT COUNT(*) AS total FROM da_journey_records"
    )

    print(result)
