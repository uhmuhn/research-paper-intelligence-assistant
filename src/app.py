# Import Streamlit to build the interactive web application.
import streamlit as st

# Import regular expressions to identify source citations in generated answers.
import re

# Import ChromaDB to retrieve research-paper passages.
import chromadb

# Import SentenceTransformer to convert questions into embeddings.
from sentence_transformers import SentenceTransformer

# Import Groq to generate answers using the hosted language model.
from groq import Groq

# Import os to access environment variables and file paths.
import os

# Import dotenv to load the API key from the project's .env file.
from dotenv import load_dotenv

# Import hashlib to generate unique fingerprints for uploaded PDF files.
import hashlib

# Import PdfReader to extract text and metadata from uploaded research papers.
from pypdf import PdfReader


# Identify the project root directory from the current app.py location.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Load the environment variables from the project's .env file.
load_dotenv(os.path.join(PROJECT_ROOT, ".env"))

# Retrieve the Groq API key securely from environment variables.
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Define the persistent ChromaDB storage directory.
VECTOR_DB_PATH = os.path.join(PROJECT_ROOT, "vector_db")

# Define the research-paper collection name.
COLLECTION_NAME = "research_papers"

# Define the embedding model used during document ingestion.
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Define the Groq model used for answer generation.
GROQ_MODEL_NAME = "openai/gpt-oss-20b"
# Define the folder where uploaded research papers will be stored.
RAW_DATA_PATH = os.path.join(PROJECT_ROOT, "data", "raw")

# Create the raw-data folder if it does not already exist.
os.makedirs(RAW_DATA_PATH, exist_ok=True)

# Generate a unique SHA-256 fingerprint for an uploaded PDF.
def calculate_file_hash(pdf_bytes):
    # Calculate and return the file's SHA-256 hash.
    return hashlib.sha256(pdf_bytes).hexdigest()


# Collect the file hashes of all research papers already stored in the project.
def get_existing_pdf_hashes():
    # Create a dictionary to store file hashes and their filenames.
    existing_hashes = {}

    # Examine every file in the raw research-paper folder.
    for filename in os.listdir(RAW_DATA_PATH):

        # Process only PDF files.
        if filename.lower().endswith(".pdf"):

            # Construct the complete path of the existing PDF.
            file_path = os.path.join(RAW_DATA_PATH, filename)

            # Read the PDF and calculate its SHA-256 fingerprint.
            with open(file_path, "rb") as pdf_file:
                file_hash = calculate_file_hash(pdf_file.read())

            # Store the fingerprint with its corresponding filename.
            existing_hashes[file_hash] = filename

    # Return all existing PDF fingerprints.
    return existing_hashes


# Save newly uploaded PDFs while preventing duplicate research papers.
def save_uploaded_pdfs(uploaded_files):
    # Retrieve fingerprints of all previously stored PDFs.
    existing_hashes = get_existing_pdf_hashes()

    # Create lists to track successfully saved and duplicate files.
    saved_files = []
    duplicate_files = []

    # Process each PDF selected by the user.
    for uploaded_file in uploaded_files:

        # Read the uploaded PDF contents.
        pdf_bytes = uploaded_file.getvalue()

        # Calculate the fingerprint of the uploaded PDF.
        file_hash = calculate_file_hash(pdf_bytes)

        # Skip the PDF if identical contents already exist.
        if file_hash in existing_hashes:
            duplicate_files.append(uploaded_file.name)
            continue

        # Extract the original filename safely.
        filename = os.path.basename(uploaded_file.name)

        # Create a path for the new PDF.
        file_path = os.path.join(RAW_DATA_PATH, filename)

        # Avoid overwriting an existing file with a different PDF.
        if os.path.exists(file_path):
            filename = (
                f"{os.path.splitext(filename)[0]}_"
                f"{file_hash[:8]}.pdf"
            )
            file_path = os.path.join(RAW_DATA_PATH, filename)

        # Save the uploaded PDF in the raw-data folder.
        with open(file_path, "wb") as pdf_file:
            pdf_file.write(pdf_bytes)

        # Record the newly saved PDF.
        saved_files.append(filename)

        # Update fingerprints to detect duplicates within this upload batch.
        existing_hashes[file_hash] = filename

    # Return the results of the upload operation.
    return saved_files, duplicate_files


# Extract text and metadata from every page of a research-paper PDF.
def extract_pdf_content(pdf_path):
    # Open the PDF document for reading.
    reader = PdfReader(pdf_path)

    # Retrieve the document's metadata.
    metadata = reader.metadata

    # Extract the paper title, using the filename if unavailable.
    title = metadata.title if metadata and metadata.title else os.path.basename(pdf_path)

    # Extract the author, using an unknown label if unavailable.
    author = metadata.author if metadata and metadata.author else "Unknown"

    # Create a list to store extracted page information.
    extracted_pages = []

    # Process each page while retaining its original page number.
    for page_number, page in enumerate(reader.pages, start=1):

        # Extract text from the current page.
        page_text = page.extract_text()

        # Store pages containing readable text.
        if page_text and page_text.strip():
            extracted_pages.append({
                "page": page_number,
                "text": page_text.strip()
            })

    # Return the paper metadata and extracted page contents.
    return {
        "title": title,
        "author": author,
        "pages": extracted_pages
    }


# Divide extracted PDF pages into overlapping text chunks while preserving page numbers.
def create_pdf_chunks(extracted_data):
    # Define the chunk size and overlap used during original ingestion.
    chunk_size = 1000
    chunk_overlap = 200

    # Create a list to store all generated chunks.
    chunks = []

    # Process each extracted page separately to preserve its page reference.
    for page_data in extracted_data["pages"]:

        # Retrieve the text and original page number.
        page_text = page_data["text"]
        page_number = page_data["page"]

        # Calculate the distance between consecutive chunk starting positions.
        step_size = chunk_size - chunk_overlap

        # Divide the current page into overlapping chunks.
        for start in range(0, len(page_text), step_size):

            # Identify the ending position of the current chunk.
            end = start + chunk_size

            # Extract the current text passage.
            chunk_text = page_text[start:end].strip()

            # Store non-empty chunks with their original page numbers.
            if chunk_text:
                chunks.append({
                    "text": chunk_text,
                    "page": page_number
                })

    # Return all generated text chunks.
    return chunks


# Attach research-paper information to every generated text chunk.
def prepare_chunk_metadata(extracted_data, chunks, filename):
    # Create a list to store metadata for each chunk.
    chunk_metadata = []

    # Retrieve the research-paper title.
    title = extracted_data["title"]

    # Retrieve the research-paper author.
    author = extracted_data["author"]

    # Process each generated chunk.
    for chunk in chunks:

        # Create metadata using the same fields as the original database.
        metadata = {
            "source": filename,
            "title": title,
            "author": author,
            "year": "Unknown",
            "page": chunk["page"]
        }

        # Store the metadata for the current chunk.
        chunk_metadata.append(metadata)

    # Return metadata corresponding to all generated chunks.
    return chunk_metadata


# Convert newly generated research-paper chunks into numerical embeddings.
def generate_chunk_embeddings(chunks):
    # Extract the text content from every chunk.
    chunk_texts = [chunk["text"] for chunk in chunks]

    # Generate embeddings using the existing lightweight model.
    embeddings = embedding_model.encode(
        chunk_texts,
        batch_size=16,
        show_progress_bar=False
    )

    # Return embeddings as lists for ChromaDB.
    return embeddings.tolist()


# Add newly processed research-paper chunks to the existing ChromaDB collection.
def add_chunks_to_database(chunks, chunk_metadata, embeddings, filename):
    # Create unique IDs for the new passages using the filename and chunk index.
    chunk_ids = [
        f"{filename}_{index}"
        for index in range(len(chunks))
    ]

    # Extract the text content of each chunk.
    documents = [chunk["text"] for chunk in chunks]

    # Add the new passages and their metadata to the existing collection.
    collection.add(
        ids=chunk_ids,
        documents=documents,
        metadatas=chunk_metadata,
        embeddings=embeddings
    )

    # Return the number of passages added to the database.
    return len(chunk_ids)


# Process a newly saved research paper from PDF extraction through database insertion.
def process_new_research_paper(filename):
    # Construct the complete path of the saved PDF.
    pdf_path = os.path.join(RAW_DATA_PATH, filename)

    # Extract text and metadata from the PDF.
    extracted_data = extract_pdf_content(pdf_path)

    # Stop processing if the PDF contains no readable text.
    if not extracted_data["pages"]:
        raise ValueError("No readable text found in the uploaded PDF.")

    # Divide the extracted text into overlapping chunks.
    chunks = create_pdf_chunks(extracted_data)

    # Prepare metadata for every generated chunk.
    chunk_metadata = prepare_chunk_metadata(
        extracted_data,
        chunks,
        filename
    )

    # Generate embeddings for all text chunks.
    embeddings = generate_chunk_embeddings(chunks)

    # Insert the new passages into the existing ChromaDB collection.
    added_count = add_chunks_to_database(
        chunks,
        chunk_metadata,
        embeddings,
        filename
    )

    # Return the processing results.
    return {
        "title": extracted_data["title"],
        "author": extracted_data["author"],
        "pages": len(extracted_data["pages"]),
        "chunks_added": added_count
    }



# Cache the embedding model so Streamlit does not reload it on every interaction.
@st.cache_resource
def load_embedding_model():
    # Load the previously used lightweight SentenceTransformer model.
    return SentenceTransformer(EMBEDDING_MODEL_NAME)


# Initialize the embedding model for question processing.
embedding_model = load_embedding_model()



# Cache the ChromaDB connection so it remains available across Streamlit interactions.
@st.cache_resource
def load_vector_database():
    # Connect to the existing persistent ChromaDB storage.
    chroma_client = chromadb.PersistentClient(path=VECTOR_DB_PATH)

    # Access the existing research-paper collection.
    research_collection = chroma_client.get_collection(
        name=COLLECTION_NAME
    )

    # Return the connected collection for retrieval.
    return research_collection


# Initialize the existing research-paper collection.
collection = load_vector_database()




# Cache the Groq client so the connection can be reused across interactions.
@st.cache_resource
def load_groq_client():
    # Check whether the Groq API key is available.
    if not GROQ_API_KEY:
        raise ValueError("GROQ_API_KEY not found. Check your .env file.")

    # Create the Groq client using the securely loaded API key.
    groq_client = Groq(api_key=GROQ_API_KEY)

    # Return the configured client.
    return groq_client


# Initialize the Groq client for answer generation.
client = load_groq_client()




# Configure the browser tab, application title, and overall page layout.
st.set_page_config(
    page_title="Research Paper Intelligence Assistant",
    page_icon="📚",
    layout="wide"
)

# Display the main application heading.
st.title("📚 Research Paper Intelligence Assistant")

# Introduce the application's main purpose.
st.write(
    "Explore machine learning research papers, ask questions, "
    "compare findings, and discover evidence-backed answers."
)

# Add a visual separator between the introduction and application content.
st.divider()



# Retrieve the total number of stored research chunks.
total_chunks = collection.count()

# Retrieve all stored metadata to identify the available research papers.
all_metadata = collection.get(include=["metadatas"])["metadatas"]

# Extract unique paper titles from the stored metadata.
paper_titles = sorted({
    metadata.get("title", metadata.get("source", "Unknown Paper"))
    for metadata in all_metadata
})

# Display the research library heading.
st.header("📖 Research Paper Library")

# Display the number of papers and stored passages.
col1, col2 = st.columns(2)

with col1:
    st.metric("Research Papers", len(paper_titles))

with col2:
    st.metric("Stored Passages", total_chunks)

# Display the available paper titles.
st.subheader("Available Papers")

for index, title in enumerate(paper_titles, start=1):
    st.write(f"{index}. {title}")

# Separate the library from the question-answering section.
st.divider()


# Create a section where users can upload additional research papers.
st.header("📤 Add Research Papers")

# Explain which file format the application accepts.
st.write("Upload one or more research papers in PDF format.")

# Allow users to select multiple PDF files.
uploaded_files = st.file_uploader(
    "Choose research papers",
    type=["pdf"],
    accept_multiple_files=True
)

# Display the names of the selected PDF files.
if uploaded_files:
    st.write("Selected files:")
    
    for uploaded_file in uploaded_files:
        st.write(f"📄 {uploaded_file.name}")



# Display a button to save and process the selected research papers.
if uploaded_files:
    if st.button("Save Uploaded Papers", key="save_uploaded_papers"):

        # Save new PDFs and identify duplicate papers.
        saved_files, duplicate_files = save_uploaded_pdfs(uploaded_files)

        # Display a warning for duplicate PDFs.
        if duplicate_files:
            st.warning(f"Skipped {len(duplicate_files)} duplicate paper(s).")

            for filename in duplicate_files:
                st.write(f"⚠️ {filename}")

        # Process every newly saved research paper.
        if saved_files:
            for filename in saved_files:

                # Display progress while processing the current paper.
                with st.spinner(f"Processing {filename}..."):

                    try:
                        # Extract, chunk, embed and store the new paper.
                        result = process_new_research_paper(filename)

                        # Confirm successful processing.
                        st.success(f"Successfully processed: {result['title']}")

                        # Display the processing results.
                        st.write(f"Author: {result['author']}")
                        st.write(f"Pages extracted: {result['pages']}")
                        st.write(f"New passages added: {result['chunks_added']}")

                    except Exception as error:
                        # Remove the saved PDF if processing fails, allowing a retry.
                        file_path = os.path.join(RAW_DATA_PATH, filename)

                        if os.path.exists(file_path):
                            os.remove(file_path)

                        # Display the processing error.
                        st.error(f"Could not process {filename}: {error}")
            

        # Inform users when no new PDFs were saved.
        elif not duplicate_files:
            st.info("No new research papers were uploaded.")



# Import shutil to save uploaded PDF files to the project directory.
import shutil






# Create a structured question library covering the research topics.
question_library = {

    "Machine Learning Fundamentals": {
        "Beginner": [
            "What is machine learning, and how does it work?",
            "How do computers learn from examples?",
            "Why do machine learning models sometimes make incorrect predictions?",
            "What is the difference between training data and testing data?",
            "Why is it important to evaluate a machine learning model?"
        ],
        "Intermediate": [
            "What is the difference between classification and regression?",
            "What is overfitting, and why does it happen?",
            "How can we prevent a machine learning model from overfitting?",
            "What is the bias-variance trade-off?",
            "Why does model performance change when training data changes?"
        ],
        "Advanced": [
            "How does model complexity influence generalisation?",
            "How do bias and variance contribute to prediction error?",
            "What factors influence the generalisation ability of ensemble models?",
            "How does the choice of model architecture affect predictive performance?",
            "What are the limitations of empirical performance evaluation?"
        ]
    },

    "Random Forests": {
        "Beginner": [
            "What is a Random Forest, in simple terms?",
            "Why does a Random Forest use multiple decision trees?",
            "How does combining multiple trees improve predictions?",
            "Why is a Random Forest generally more reliable than a single decision tree?",
            "Can adding more trees improve a Random Forest?"
        ],
        "Intermediate": [
            "How does bootstrap sampling work in Random Forests?",
            "What is the role of random feature selection?",
            "Why is correlation between individual trees important?",
            "How does majority voting produce the final classification?",
            "What is out-of-bag error, and how is it useful?"
        ],
        "Advanced": [
            "Why does Random Forest generalisation error approach a limiting value as trees increase?",
            "How do classifier strength and correlation influence Random Forest performance?",
            "How does the number of randomly selected features affect ensemble diversity?",
            "What theoretical guarantees explain the convergence of Random Forest predictions?",
            "What are the limitations of Random Forests in high-dimensional datasets?"
        ]
    },

    "Boosting Algorithms": {
        "Beginner": [
            "What is boosting, and why is it used?",
            "How is boosting different from Random Forests?",
            "Why do boosting algorithms build models sequentially?",
            "How can several weak models become a strong predictive model?",
            "What problems can boosting algorithms solve?"
        ],
        "Intermediate": [
            "How does AdaBoost focus on incorrectly classified observations?",
            "How does gradient boosting reduce prediction errors?",
            "What role does the learning rate play in boosting?",
            "Why is the number of boosting iterations important?",
            "How can boosting models overfit?"
        ],
        "Advanced": [
            "How does gradient boosting optimise a differentiable loss function?",
            "How do regularisation techniques control boosting model complexity?",
            "How does the learning rate interact with the number of estimators?",
            "What are the computational trade-offs of sequential boosting?",
            "How do different loss functions influence boosting performance?"
        ]
    },

    "XGBoost, LightGBM and CatBoost": {
        "Beginner": [
            "What are XGBoost, LightGBM and CatBoost?",
            "Why are specialised boosting libraries used?",
            "What makes these algorithms popular for tabular data?",
            "Are XGBoost, LightGBM and CatBoost different from ordinary gradient boosting?",
            "When might someone choose one boosting algorithm over another?"
        ],
        "Intermediate": [
            "How does XGBoost use regularisation?",
            "How does LightGBM's histogram-based learning work?",
            "What is leaf-wise tree growth in LightGBM?",
            "How does CatBoost handle categorical features?",
            "How do these algorithms differ in their tree-building strategies?"
        ],
        "Advanced": [
            "How do XGBoost, LightGBM and CatBoost differ in computational efficiency?",
            "What are the trade-offs between leaf-wise and level-wise tree growth?",
            "How does ordered boosting help CatBoost reduce prediction shift?",
            "How do regularisation mechanisms differ across these libraries?",
            "Under what conditions might one boosting implementation outperform another?"
        ]
    },

    "Model Evaluation": {
        "Beginner": [
            "How do we know whether a machine learning model is performing well?",
            "What does accuracy actually tell us?",
            "Why can accuracy be misleading?",
            "What is the difference between false positives and false negatives?",
            "Why should we test a model on data it has never seen?"
        ],
        "Intermediate": [
            "What is the difference between precision and recall?",
            "How does the F1-score balance precision and recall?",
            "What does the ROC-AUC score measure?",
            "When is the Precision-Recall curve more useful than the ROC curve?",
            "How does changing a classification threshold affect predictions?"
        ],
        "Advanced": [
            "How should evaluation metrics be selected for imbalanced datasets?",
            "What is the difference between ROC-AUC and PR-AUC?",
            "How does threshold optimisation affect classification decisions?",
            "Why is cross-validation important for reliable model evaluation?",
            "How can data leakage lead to misleading evaluation results?"
        ]
    },

    "Explainable AI and SHAP": {
        "Beginner": [
            "Why should we understand how a machine learning model makes predictions?",
            "What does explainable artificial intelligence mean?",
            "Why are some machine learning models difficult to understand?",
            "How can we find out which features influence a prediction?",
            "What is SHAP, in simple terms?"
        ],
        "Intermediate": [
            "How do SHAP values explain individual predictions?",
            "What is the difference between global and local explanations?",
            "How do feature importance plots help interpret a model?",
            "Why can two observations receive different explanations?",
            "What is the difference between SHAP and traditional feature importance?"
        ],
        "Advanced": [
            "How are Shapley values derived from cooperative game theory?",
            "How does TreeSHAP compute explanations for tree-based models?",
            "What assumptions influence the interpretation of SHAP values?",
            "How does feature dependence affect SHAP explanations?",
            "What are the computational advantages and limitations of TreeSHAP?"
        ]
    },

    "Model Interpretation and Reliability": {
        "Beginner": [
            "Can we trust every prediction made by a machine learning model?",
            "Why is understanding model decisions important?",
            "What happens when a model learns patterns that do not represent reality?",
            "How can biased data affect machine learning predictions?",
            "Why should businesses understand the decisions made by AI systems?"
        ],
        "Intermediate": [
            "How can feature importance reveal model behaviour?",
            "What is the difference between model interpretability and explainability?",
            "How can correlated features affect model interpretation?",
            "Why might explanations differ between machine learning models?",
            "How can we identify unreliable model predictions?"
        ],
        "Advanced": [
            "What are the limitations of post-hoc explanation methods?",
            "How can feature dependence distort model explanations?",
            "How should explanation stability be evaluated?",
            "What is the relationship between predictive accuracy and interpretability?",
            "How can explanation methods support model auditing?"
        ]
    },

    "Comparisons and Research Questions": {
        "Beginner": [
            "Which is easier to understand: a decision tree or a Random Forest?",
            "Why do researchers compare different machine learning algorithms?",
            "Can a more complicated model always produce better predictions?",
            "Why might two models give different predictions for the same data?",
            "How do researchers decide which machine learning model is better?"
        ],
        "Intermediate": [
            "How do Random Forests and gradient boosting differ?",
            "How do bagging and boosting reduce prediction errors differently?",
            "How do XGBoost, LightGBM and CatBoost compare?",
            "How do different ensemble methods handle overfitting?",
            "How do model accuracy and interpretability trade off against each other?"
        ],
        "Advanced": [
            "What theoretical differences distinguish bagging from boosting?",
            "How do ensemble diversity and individual model strength affect performance?",
            "How do the research papers compare the computational efficiency of tree ensembles?",
            "What limitations and research gaps are identified across the papers?",
            "Which findings are consistent or contradictory across the research papers?"
        ]
    }
}





# Display the question library section.
st.header("💡 Explore Research Questions")

# Explain how users can explore the available questions.
st.write(
    "Not sure what to ask? Choose a topic and difficulty level "
    "to discover questions you can explore using the research papers."
)

# Create a dropdown containing all available research topics.
selected_topic = st.selectbox(
    "Choose a research topic",
    options=list(question_library.keys())
)

# Create a dropdown for selecting the question difficulty.
selected_level = st.selectbox(
    "Choose your knowledge level",
    options=["Beginner", "Intermediate", "Advanced"]
)

# Retrieve questions matching the selected topic and difficulty.
selected_questions = question_library[selected_topic][selected_level]

# Display the questions under the selected category.
st.subheader(f"{selected_topic} — {selected_level}")

for index, question in enumerate(selected_questions, start=1):
    st.write(f"{index}. {question}")

# Separate the question library from the question-answering interface.
st.divider()




# Store the selected suggested question across Streamlit reruns.
if "selected_question" not in st.session_state:
    st.session_state.selected_question = ""

# Display the clickable suggested questions.
for index, question in enumerate(selected_questions):

    # Create a button for each suggested question.
    if st.button(question, key=f"suggested_question_{index}"):

        # Store the selected question for the question input.
        st.session_state.selected_question = question
        # Transfer the selected suggestion into the main question input.
        st.session_state.user_question = question

# Separate the question suggestions from the main question input.
st.divider()

# Display the main question-answering section.
st.header("🔍 Ask a Research Question")

# Explain how users can interact with the research assistant.
st.write(
    "Select a suggested question above or type your own question below."
)

# Create a text input that accepts questions from users.
user_question = st.text_area(
    "Enter your research question",
    height=100,
    key="user_question",
    placeholder="For example: Why does Random Forest reduce overfitting?"
)





# Retrieve the most relevant research passages for a user's question.
def retrieve_research_passages(question, top_k=10):

    # Convert the user's question into a numerical embedding.
    question_embedding = embedding_model.encode([question]).tolist()

    # Search the existing ChromaDB collection for similar research passages.
    results = collection.query(
        query_embeddings=question_embedding,
        n_results=top_k,
        include=["documents", "metadatas", "distances"]
    )

    # Keep passages whose distance is within the provisional relevance threshold.
    accepted_passages = []

    for index, distance in enumerate(results["distances"][0]):

        # Accept the passage only if its distance is sufficiently low.
        if distance <= 1.4:

            # Store the passage text, metadata, and distance together.
            accepted_passages.append({
                "text": results["documents"][0][index],
                "metadata": results["metadatas"][0][index],
                "distance": distance
            })

    # Return the relevant research passages.
    return accepted_passages




# Organise retrieved passages into a structured context for the language model.
def prepare_research_context(passages):

    # Return an empty message when no relevant passages are available.
    if not passages:
        return "No relevant research evidence was retrieved."

    # Create a list to store the formatted research passages.
    context_parts = []

    # Process each retrieved passage and its metadata.
    for index, passage in enumerate(passages, start=1):

        # Extract the passage metadata and original text.
        metadata = passage["metadata"]
        text = passage["text"]

        # Retrieve the paper details from the metadata.
        title = metadata.get("title", metadata.get("source", "Unknown Paper"))
        author = metadata.get("author", "Unknown Author")
        year = metadata.get("year", "Unknown Year")
        page = metadata.get("page", "Unknown Page")

        # Format the passage with a unique source identifier.
        formatted_passage = (
            f"[S{index}]\n"
            f"Paper: {title}\n"
            f"Author: {author}\n"
            f"Year: {year}\n"
            f"Page: {page}\n"
            f"Evidence: {text}"
        )

        # Add the formatted passage to the research context.
        context_parts.append(formatted_passage)

    # Combine all passages into one context string.
    return "\n\n".join(context_parts)



# Define instructions that restrict answers to the retrieved research evidence.

SYSTEM_PROMPT = """
You are a Research Paper Intelligence Assistant specialising in
machine learning and predictive analytics.

Your task is to answer users' questions using ONLY the research
passages provided in the context.

Follow these rules carefully:

1. Use only information directly supported by the provided passages.
2. Do not invent facts, statistics, findings, or explanations.
3. Every factual claim MUST have at least one citation.
4. Use citations in the exact format [S1], [S2], or [S1, S2].
5. Place citations immediately after the claims they support.
6. For comparison tables, include citations inside every row
   containing research findings.
7. When comparing papers, distinguish their individual findings
   and cite the relevant paper for each finding.
8. Never create, modify, or guess source identifiers.
9. Do not make unsupported comparisons or conclusions.
10. Explain technical concepts in simple language when appropriate.
11. If evidence is insufficient, clearly acknowledge the limitation.
12. Do not use outside knowledge to fill gaps in the evidence.
13. Provide a clear, organised and relevant answer.

IMPORTANT CITATION REQUIREMENT:
An answer without valid source citations is incomplete.
Do not produce factual paragraphs or comparison-table rows
without citations.

If the research passages do not contain sufficient evidence,
respond with:

"The retrieved research passages do not provide sufficient
evidence to answer this question."
"""




# Generate an evidence-grounded answer using the Groq language model.
def generate_research_answer(question, research_context):

    # Send the question and retrieved evidence to the Groq model.
    response = client.chat.completions.create(
        model=GROQ_MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": (
                    f"Research Context:\n{research_context}\n\n"
                    f"User Question:\n{question}"
                )
            }
        ],
        temperature=0.1,
        max_completion_tokens=1500
    )

    # Display the raw answer generated by Groq for debugging.
    raw_answer = response.choices[0].message.content.strip()
    print("\nRAW GENERATED ANSWER:\n", raw_answer)

    return raw_answer



# Validate answer citations and identify the research passages actually cited.
def validate_answer_citations(answer, passages):

    # Create a dictionary mapping source identifiers to retrieved passages.
    source_dictionary = {
        f"S{index}": passage
        for index, passage in enumerate(passages, start=1)
    }

    # Extract all source identifiers, allowing spaces and multiple citations inside brackets.
    cited_ids = set(re.findall(r"S\d+", answer))

    # Remove square brackets to match the source dictionary keys.
    normalized_ids = {source.strip("[]") for source in cited_ids}

    # Identify citations that do not exist in the retrieved passages.
    invalid_ids = normalized_ids - set(source_dictionary.keys())

    # Reject the answer if it contains an invalid source reference.
    if invalid_ids:
        raise ValueError(
            f"Invalid source citations found: {sorted(invalid_ids)}"
        )

    # Keep only the research passages cited in the answer.
    cited_sources = {
        source_id: source_dictionary[source_id]
        for source_id in normalized_ids
    }

    # Return the validated answer and its supporting research passages.
    return {
        "answer": answer,
        "sources": cited_sources
    }



# Run the complete RAG pipeline for a user's research question.
def answer_research_question(question):

    # Retrieve the five most relevant research passages.
    passages = retrieve_research_passages(question)

    # Stop if no passages meet the relevance threshold.
    if not passages:
        return {
            "answer": (
                "The retrieved research passages do not provide "
                "sufficient evidence to answer this question."
            ),
            "sources": {}
        }

    # Organise the retrieved passages into structured research context.
    research_context = prepare_research_context(passages)

    # Generate an answer using the Groq language model.
    generated_answer = generate_research_answer(
        question,
        research_context
    )

    # Validate citations and retrieve their corresponding source passages.
    validated_response = validate_answer_citations(
        generated_answer,
        passages
    )

    # Return the complete application response.
    return validated_response


# Create a button that starts the research question-answering process.
if st.button("🔎 Ask Research Assistant", type="primary"):

    # Check whether the user has entered a question.
    if not user_question.strip():

        # Display a warning if the question input is empty.
        st.warning("Please enter a research question.")

    else:

        # Display a loading indicator while the RAG pipeline runs.
        with st.spinner("Searching research papers and generating your answer..."):

            try:
                # Run the complete research question-answering pipeline.
                response = answer_research_question(user_question)

                # Display the generated research answer.
                st.subheader("📝 Research Answer")
                st.markdown(response["answer"])

                # Display the supporting research passages when available.
                if response["sources"]:

                    st.subheader("📚 Supporting Research Evidence")

                    # Display each cited source with its paper details.
                    for source_id, passage in response["sources"].items():

                        # Extract the metadata associated with the passage.
                        metadata = passage["metadata"]

                        # Display the source identifier and paper information.
                        with st.expander(
                            f"{source_id} — "
                            f"{metadata.get('title', metadata.get('source', 'Unknown Paper'))}"
                        ):

                            st.write(
                                f"**Author:** {metadata.get('author', 'Unknown Author')}"
                            )

                            st.write(
                                f"**Year:** {metadata.get('year', 'Unknown Year')}"
                            )

                            st.write(
                                f"**Page:** {metadata.get('page', 'Unknown Page')}"
                            )

                            st.write("**Original Research Passage:**")
                            st.write(passage["text"])

            except Exception as error:

                # Display a friendly error message if the request fails.
                st.error(
                    "Something went wrong while processing your question. "
                    "Please try again."
                )

                # Print the technical error in the terminal for debugging.
                print(f"Application error: {error}")


