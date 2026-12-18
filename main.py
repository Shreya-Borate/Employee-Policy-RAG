from src.rag_pipeline import run_rag_pipeline


def main():
    print("RAG Assistant (type exit to quit)")
    while True:
        question = input("\nAsk a question: ")
        if question.strip().lower() == "exit":
            break
        try:
            result = run_rag_pipeline(question)
        except Exception as error:
            print("Error: " + str(error))
            continue

        print("\nAnswer:")
        print(result["answer"])
        print("\nSources:")
        for ref in result["sources"]:
            print("- " + str(ref.get("source")) + " (page " + str(ref.get("page")) + ")")
        print("\nRetrieved chunks: " + str(len(result["retrieved_documents"])))


if __name__ == "__main__":
    main()
