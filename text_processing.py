import re
import nltk
from PyPDF2 import PdfReader
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Download necessary NLTK data (if not already present)
try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('punkt')
    nltk.download('stopwords')

class TextProcessor:
    def __init__(self):
        # Initialize NLTK Stemmer for English
        self.stemmer = PorterStemmer()
        
        # Initialize NLTK Stopwords for English
        self.stop_words = set(stopwords.words('english'))

    def extract_text_from_pdf(self, pdf_path):
        """Extracts text from a PDF file."""
        text = ""
        try:
            reader = PdfReader(pdf_path)
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + " "
        except Exception as e:
            print(f"Error reading {pdf_path}: {e}")
        return text

    def preprocess(self, text):
        """
        Performs full text preprocessing for English:
        1. Case folding (lowercase)
        2. Cleaning (remove special chars, numbers)
        3. Tokenization
        4. Stopword removal
        5. Stemming
        """
        # 1. Case Folding
        text = text.lower()
        
        # 2. Cleaning (Keep only letters and spaces)
        text = re.sub(r'[^a-z\s]', ' ', text)
        
        # 3. Tokenization
        tokens = nltk.word_tokenize(text)
        
        # 4. Stopword Removal and 5. Stemming
        processed_tokens = []
        for token in tokens:
            if token not in self.stop_words:
                stemmed_token = self.stemmer.stem(token)
                processed_tokens.append(stemmed_token)
        
        return processed_tokens

    def preprocess_light(self, text):
        """
        Faster preprocessing WITHOUT stemming.
        Used for summarization to improve response time.
        """
        # 1. Case Folding
        text = text.lower()
        
        # 2. Cleaning
        text = re.sub(r'[^a-z\s]', ' ', text)
        
        # 3. Tokenization
        tokens = nltk.word_tokenize(text)
        
        # 4. Stopword Removal only
        processed_tokens = [t for t in tokens if t not in self.stop_words]
        
        return processed_tokens

if __name__ == "__main__":
    # Test
    tp = TextProcessor()
    sample = "This is an example sentence for TESTING the Information Retrieval system."
    print("Original:", sample)
    print("Processed:", tp.preprocess(sample))
    print("Light:", tp.preprocess_light(sample))
