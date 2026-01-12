from search_engine import SearchEngine
import time

def evaluate():
    """
    Evaluates the IR system using simulated ground truth.
    Since we don't have a labeled test set, we will simulate one query.
    """
    dataset_path = r"c:\Users\ASUS\Downloads\Project Datmin\Dataset1"
    
    print("Initializing Engine for Evaluation...")
    engine = SearchEngine(dataset_path)
    
    cache_file = "search_engine_v2.pkl"
    if os.path.exists(cache_file):
        try:
            engine.load_state(cache_file)
        except:
            engine.load_documents()
            engine.build_index()
            # engine.save_state(cache_file) # Optional: save if not exists
    else:
        engine.load_documents()
        engine.build_index()
    
    # Test Query
    query = "programming algorithm" 
    
    # Simulated Ground Truth (Assuming we manually know which docs are relevant)
    # Since I don't know the file content, I will assume top 5 results from initial search are "Relevant"
    # for the sake of demonstrating the code structure for Precision/Recall.
    # In a real scenario, 'relevant_docs' must be a set of predefined Doc IDs.
    
    print(f"\nEvaluating Query: '{query}'")
    results = engine.search(query, top_k=10)
    retrieved_docs = [r['id'] for r in results]
    
    # Let's mock relevance for demonstration:
    # Assume any document with 'algorithm' in title or high score is relevant
    relevant_docs = set()
    for doc_id, doc in engine.documents.items():
        if 'algorithm' in doc['title'].lower() or 'programming' in doc['title'].lower():
            relevant_docs.add(doc_id)
            
    if not relevant_docs:
        print("No documents found with keywords in title to use as Ground Truth.")
        print("Using top 5 returned docs as pseudo-relevant for calculation demo.")
        relevant_docs = set(retrieved_docs[:5])
    
    # Calculate Metrics
    retrieved_set = set(retrieved_docs)
    tp = len(relevant_docs.intersection(retrieved_set))
    fp = len(retrieved_set - relevant_docs)
    fn = len(relevant_docs - retrieved_set)
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    print("\n--- Evaluation Results ---")
    print(f"Total Documents: {engine.N}")
    print(f"Relevant Documents (Ground Truth): {len(relevant_docs)}")
    print(f"Retrieved Documents (Top-K): {len(retrieved_docs)}")
    print(f"True Positives (TP): {tp}")
    print(f"False Positives (FP): {fp}")
    print(f"False Negatives (FN): {fn}")
    print("-" * 30)
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")

if __name__ == "__main__":
    evaluate()
