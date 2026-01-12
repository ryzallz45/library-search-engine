import os
import math
import pickle
import numpy as np
from collections import defaultdict, Counter
from text_processing import TextProcessor

class SearchEngine:
    def __init__(self, dataset_path):
        self.dataset_path = dataset_path
        self.processor = TextProcessor()
        self.documents = {}  # id -> {title, path, raw_text, tokens}
        self.inverted_index = defaultdict(list) # term -> [(doc_id, tf), ...]
        self.df = defaultdict(int) # term -> doc_frequency
        self.idf = {} # term -> idf_score
        self.doc_vectors = {} # doc_id -> {term: tf-idf} (sparse representation)
        self.vocabulary = set()
        self.N = 0

    def save_state(self, filepath):
        """Saves the current state of indices to a pickle file."""
        print(f"Saving index to {filepath}...")
        state = {
            'documents': self.documents,
            'inverted_index': self.inverted_index,
            'df': self.df,
            'idf': self.idf,
            'doc_vectors': self.doc_vectors,
            'vocabulary': self.vocabulary,
            'N': self.N
        }
        with open(filepath, 'wb') as f:
            pickle.dump(state, f)
        print("Index saved successfully.")

    def load_state(self, filepath):
        """Loads state from a pickle file."""
        print(f"Loading index from {filepath}...")
        with open(filepath, 'rb') as f:
            state = pickle.load(f)
            self.documents = state['documents']
            self.inverted_index = state['inverted_index']
            self.df = state['df']
            self.idf = state['idf']
            self.doc_vectors = state['doc_vectors']
            self.vocabulary = state['vocabulary']
            self.N = state['N']
        print("Index loaded successfully.")
        
    def load_documents(self):
        """Loads PDFs from dataset folder and processes them."""
        print(f"Loading documents from {self.dataset_path}...")
        files = [f for f in os.listdir(self.dataset_path) if f.lower().endswith('.pdf')]
        self.N = len(files)
        
        for idx, filename in enumerate(files):
            file_path = os.path.join(self.dataset_path, filename)
            doc_id = idx + 1 # 1-based index
            
            # Extract Text
            raw_text = self.processor.extract_text_from_pdf(file_path)
            
            # Preprocess
            tokens = self.processor.preprocess(raw_text)
            
            # Feature Selection: Eliminate rare terms handled later or filtering here roughly?
            # We'll keep all for now and filter by DF later if needed
            
            self.documents[doc_id] = {
                'id': doc_id,
                'title': filename.replace('.pdf', '').replace('_', ' '),
                'filename': filename,
                'tokens': tokens,
                'raw_text': raw_text
            }
            print(f"[{idx+1}/{self.N}] Processed {filename}")

    def build_index(self):
        """Builds Inverted Index and computes TF-IDF."""
        print("Building Inverted Index...")
        
        # 1. Calculate TF and Document Frequencies
        for doc_id, doc_data in self.documents.items():
            tokens = doc_data['tokens']
            term_counts = Counter(tokens)
            max_freq = max(term_counts.values()) if term_counts else 1
            
            for term, count in term_counts.items():
                # Normalized TF (augmented frequency to prevent bias for long docs)
                # tf = 0.5 + 0.5 * (count / max_freq)
                # Or standard log normalization: 1 + log(count)
                # Or just raw count. Let's use Raw Count / Total Words (Standard TF)
                tf = count / len(tokens)
                
                self.inverted_index[term].append((doc_id, tf))
                self.df[term] += 1
                self.vocabulary.add(term)
        
        # 2. Feature Selection: Remove terms with DF < 2
        terms_to_remove = [term for term, count in self.df.items() if count < 2]
        for term in terms_to_remove:
            if term in self.inverted_index:
                del self.inverted_index[term]
            if term in self.vocabulary:
                self.vocabulary.remove(term)
            del self.df[term]
            
        print(f"Removed {len(terms_to_remove)} rare terms. Vocabulary size: {len(self.vocabulary)}")

        # 3. Calculate IDF
        for term in self.vocabulary:
            # IDF = log(N / DF)
            self.idf[term] = math.log10(self.N / (self.df[term] + 1)) # +1 smoothing
            
        # 4. Precompute Document Vectors (TF-IDF)
        for term, postings in self.inverted_index.items():
            for doc_id, tf in postings:
                if doc_id not in self.doc_vectors:
                    self.doc_vectors[doc_id] = {}
                self.doc_vectors[doc_id][term] = tf * self.idf[term]

    def process_query(self, query):
        """Converts query to TF-IDF vector."""
        tokens = self.processor.preprocess(query)
        term_counts = Counter(tokens)
        query_vector = {}
        
        max_freq = max(term_counts.values()) if term_counts else 1
        
        for term, count in term_counts.items():
            if term in self.vocabulary:
                # TF for query
                tf = count / len(tokens) 
                # TF-IDF for query
                query_vector[term] = tf * self.idf[term]
                
        return query_vector

    def cosine_similarity(self, vec1, vec2):
        """Calculates Cosine Similarity between two sparse vectors."""
        intersection = set(vec1.keys()) & set(vec2.keys())
        numerator = sum([vec1[x] * vec2[x] for x in intersection])
        
        sum1 = sum([vec1[x]**2 for x in vec1])
        sum2 = sum([vec2[x]**2 for x in vec2])
        denominator = math.sqrt(sum1) * math.sqrt(sum2)
        
        if not denominator:
            return 0.0
        return numerator / denominator

    def search(self, query, top_k=10):
        """Searches for documents matching the query."""
        query_vec = self.process_query(query)
        scores = []
        
        # Optimization: Only check documents that contain at least one query term
        candidate_docs = set()
        for term in query_vec:
            if term in self.inverted_index:
                for doc_id, _ in self.inverted_index[term]:
                    candidate_docs.add(doc_id)
        
        for doc_id in candidate_docs:
            doc_vec = self.doc_vectors.get(doc_id, {})
            score = self.cosine_similarity(query_vec, doc_vec)
            if score > 0:
                scores.append((doc_id, score))
        
        # Ranking
        scores.sort(key=lambda x: x[1], reverse=True)
        
        results = []
        for doc_id, score in scores[:top_k]:
            doc = self.documents[doc_id]
            summary = self.summarize(doc['raw_text'], query_vec)
            results.append({
                'id': doc_id,
                'title': doc['title'],
                'score': round(score, 4),
                'filename': doc['filename'],
                'summary': summary
            })
            
        return results

    def get_document_details(self, doc_id, query=None):
        """Retrieves detailed debug info for a document."""
        doc = self.documents.get(doc_id)
        if not doc:
            return None
            
        details = {
            'doc': doc,
            'stats': {
                'vocab_size': len(self.vocabulary),
                'total_docs': self.N
            }
        }
        
        # 1. Preprocessing Demo (First 200 chars)
        raw_snippet = doc['raw_text'][:200] + "..."
        tokens_snippet = doc['tokens'][:20] # First 20 tokens
        details['preprocessing'] = {
            'raw': raw_snippet,
            'tokens': tokens_snippet
        }
        
        # 2. TF-IDF (Top 10 terms)
        if doc_id in self.doc_vectors:
            vector = self.doc_vectors[doc_id]
            # Sort by score descending
            sorted_terms = sorted(vector.items(), key=lambda x: x[1], reverse=True)[:10]
            details['tfidf'] = sorted_terms
            
            # 4. Inverted Index Sample
            inverted_sample = []
            for term, score in sorted_terms:
                if term in self.inverted_index:
                    postings = self.inverted_index[term]
                    # Format: "D1, D4"
                    # limiting to first 10 docs to avoid clutter if common term
                    sorted_postings = sorted(postings, key=lambda x: x[0])
                    doc_refs = [f"D{pid}" for pid, _ in sorted_postings]
                    
                    # If too many, show first few and count
                    if len(doc_refs) > 15:
                         doc_str = ", ".join(doc_refs[:15]) + f", ... ({len(doc_refs)} docs)"
                    else:
                         doc_str = ", ".join(doc_refs)
                         
                    inverted_sample.append({
                        'term': term, 
                        'docs': doc_str
                    })
            details['inverted_index'] = inverted_sample
            
            # 5. Feature Selection Debug
            # Compare unique tokens in doc vs vocabulary
            doc_tokens_set = set(doc['tokens'])
            selected_features = []
            removed_features = []
            
            for token in doc_tokens_set:
                if token in self.vocabulary:
                    selected_features.append(token)
                else:
                    removed_features.append(token)
            
            # Sort for display
            selected_features.sort()
            removed_features.sort()
            
            details['feature_selection'] = {
                'total_unique': len(doc_tokens_set),
                'selected_count': len(selected_features),
                'removed_count': len(removed_features),
                'selected_sample': selected_features[:100], # Show up to 100
                'removed_sample': removed_features # Show all removed (usually few)
            }

        # 3. Query & Ranking (if query provided)
        if query:
            q_vec = self.process_query(query)
            doc_vec = self.doc_vectors.get(doc_id, {})
            
            # Intersection
            intersection = []
            for term in q_vec:
                if term in doc_vec:
                    intersection.append({
                        'term': term, 
                        'q_weight': f"{q_vec[term]:.4f}", 
                        'd_weight': f"{doc_vec[term]:.4f}"
                    })
            
            score = self.cosine_similarity(q_vec, doc_vec)
            details['ranking'] = {
                'query': query,
                'score': f"{score:.4f}",
                'intersection': intersection
            }
            
            # Summarization
            summary = self.summarize(doc['raw_text'], q_vec)
            details['summary'] = summary
        else:
            details['summary'] = doc['raw_text'][:300] + "..."
            
        return details
    def summarize(self, text, query_vec, num_sentences=2):
        """
        Simple extractive summarization.
        Prioritizes sentences containing query terms with high weight.
        OPTIMIZED: Uses preprocess_light (no stemming) to fit within time constraints.
        """
        # Split into sentences (simple split by .)
        sentences = text.replace('..', '.').replace('\n', ' ').split('.')
        sentences = [s.strip() for s in sentences if len(s) > 75] # Filter short garbage
        
        # Optimization: Limit to checking first 200 sentences to ensure speed
        sentences = sentences[:200]
        
        sentence_scores = []
        
        # Create a set of query terms for fast lookup (handling both stemmed vs unstemmed roughly)
        # Since we are using preprocess_light, we might miss stemmed matches (running vs run).
        # We can try to stem the query terms only, but we are matching against unstemmed text.
        # Simple heuristic: Check if query word matches token strictly.
        
        query_terms = set(query_vec.keys())
        
        for sent in sentences:
            # Use Light Preprocessing (No Stemming) -> Speed O(1) compared to O(N) stemming
            tokens = self.processor.preprocess_light(sent)
            score = 0
            
            # Simple keyword matching
            for token in tokens:
                # Approximate match: check if token starts with stem or stem is in token
                # This is crude but fast.
                for q_term in query_terms:
                    if q_term in token or token in q_term:
                        score += 5 # High score for match
                
                # Base importance (length/density)
                score += 0.1
            
            sentence_scores.append((score, sent))
            
        sentence_scores.sort(key=lambda x: x[0], reverse=True) # Sort by score
        
        # Return top N sentences
        top_sentences = sorted(sentence_scores[:num_sentences], key=lambda x: -x[0]) # Keep original order if possible? No, finding highest score.
        # Actually usually we want them in original order of appearance?
        # Let's just return the highest scoring ones combined.
        
        return " ... ".join([s[1] for s in top_sentences]) + "..."
