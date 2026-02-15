from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy
from datasets import Dataset

def evaluate_rag(questions, answers, contexts):
    data = {
        'question': questions,
        'answer': answers,
        'contexts': contexts
    }
    dataset = Dataset.from_dict(data)
    results = evaluate(
        dataset=dataset,
        metrics=[faithfulness, answer_relevancy]
    )
    return results

if __name__ == "__main__":
    qs = ["What is Ragas?"]
    ans = ["Ragas is a library for RAG evaluation."]
    ctxs = [["Ragas is a library for evaluating RAG pipelines."]]
    
    print(evaluate_rag(qs, ans, ctxs))
