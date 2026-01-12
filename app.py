from flask import Flask, render_template, request, jsonify
from search_engine import SearchEngine
import os
import time

app = Flask(__name__)

# Config
DATASET_PATH = r"c:\Users\ASUS\Downloads\Project Datmin\Dataset1"
CACHE_FILE = "search_engine_v2.pkl"
search_engine = None

def initialize_engine():
    global search_engine
    search_engine = SearchEngine(DATASET_PATH)
    start_time = time.time()
    
    if os.path.exists(CACHE_FILE):
        try:
            search_engine.load_state(CACHE_FILE)
            print(f"Engine loaded from cache in {time.time() - start_time:.2f} seconds.")
        except Exception as e:
            print(f"Error loading cache: {e}. Rebuilding...")
            if not os.path.exists(DATASET_PATH):
                print(f"WARNING: Dataset path {DATASET_PATH} does not exist!")
                return
            search_engine.load_documents()
            search_engine.build_index()
            search_engine.save_state(CACHE_FILE)
            print(f"Engine rebuilt and saved in {time.time() - start_time:.2f} seconds.")
    else:
        if not os.path.exists(DATASET_PATH):
            print(f"WARNING: Dataset path {DATASET_PATH} does not exist!")
            return
        
        search_engine.load_documents()
        search_engine.build_index()
        search_engine.save_state(CACHE_FILE)
        print(f"Engine initialized and saved in {time.time() - start_time:.2f} seconds.")

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/search')
def search():
    query = request.args.get('q', '')
    if not query:
        return render_template('index.html')
    
    start_time = time.time()
    results = search_engine.search(query, top_k=20)
    elapsed_time = time.time() - start_time
    
    return render_template('results.html', query=query, results=results, time=elapsed_time, count=len(results))

@app.route('/book/<int:doc_id>')
def book_detail(doc_id):
    query = request.args.get('q', None)
    
    details = search_engine.get_document_details(doc_id, query)
    
    if not details:
        return "Book not found", 404
    
    return render_template('book_detail.html', details=details)

if __name__ == '__main__':
    print("Initializing Search Engine...")
    initialize_engine()
    app.run(debug=True)
