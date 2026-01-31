import streamlit as st
from dotenv import load_dotenv
from PyPDF2 import PdfReader
from langchain.text_splitter import CharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationalRetrievalChain
import os
import io
import textwrap
try:
    from reportlab.pdfgen import canvas
    from reportlab.lib.pagesizes import letter
    REPORTLAB_AVAILABLE = True
except ImportError as e:
    st.error(f"reportlab module not found: {e}. PDF download functionality will be disabled.")
    REPORTLAB_AVAILABLE = False
from htmltemplats import css,user_message_template, bot_message_template, display_conversation
from ai_detector import analyze_full_document



def get_pdf_text(PDF_Documents):
    text = ""
    for pdf in PDF_Documents:
        pdf_reader = PdfReader(pdf)
        for page in pdf_reader.pages:
            text += page.extract_text()
    return text

def get_text_chunks(text):
    # split the text into chunks
    text_splitter = CharacterTextSplitter(
        separator="\n",
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )
    chunks =text_splitter.split_text(text)
    return chunks

def get_vectorstore(text_chunks):
    # Validate and clean chunks
    cleaned = [t for t in text_chunks if t and t.strip()]
    if not cleaned:
        raise ValueError("No text chunks available to create vectorstore. Ensure PDFs contain selectable text.")

    # Use fast, lightweight HuggingFace embeddings to avoid OpenAI quota and speed up processing
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    # Quick sanity-check that embeddings produce vectors (helpful for debugging model availability)
    try:
        sample = embeddings.embed_documents([cleaned[0]])
        if not sample or not isinstance(sample, list) or len(sample[0]) == 0:
            raise RuntimeError("Embeddings returned empty vectors. Check model availability and internet connection.")
    except Exception as e:
        # Surface a helpful error message
        raise RuntimeError(f"Failed to generate embeddings: {e}")

    # Build FAISS vectorstore
    vectorstore = FAISS.from_texts(texts=cleaned, embedding=embeddings)
    return vectorstore


def text_to_pdf_bytes(text: str, title: str = "Document") -> bytes:
    """Convert plain text to a simple PDF (bytes) using reportlab."""
    if not REPORTLAB_AVAILABLE:
        return None
    buffer = io.BytesIO()
    c = canvas.Canvas(buffer, pagesize=letter)
    width, height = letter
    margin = 40
    max_width = width - 2 * margin
    y = height - margin
    c.setFont("Helvetica", 10)

    # Title
    c.setFont("Helvetica-Bold", 12)
    c.drawString(margin, y, title)
    y -= 20
    c.setFont("Helvetica", 10)

    # Wrap text and write lines, paginate as needed
    for paragraph in text.split("\n\n"):
        lines = textwrap.wrap(paragraph, width=95)
        for line in lines:
            if y < margin + 20:
                c.showPage()
                c.setFont("Helvetica", 10)
                y = height - margin
            c.drawString(margin, y, line)
            y -= 14
        # Add space between paragraphs
        y -= 6
        if y < margin + 20:
            c.showPage()
            c.setFont("Helvetica", 10)
            y = height - margin

    c.save()
    buffer.seek(0)
    return buffer.read()

def get_conversation_chain(vectorstore):
    # Use local Ollama model by default (falls back to OpenAI if not configured)
    use_ollama = os.getenv("USE_OLLAMA", "true").lower() in ("1", "true", "yes")
    if use_ollama:
        ollama_model = os.getenv("OLLAMA_MODEL", "qwen3-coder:480b-cloud")
        llm = ChatOllama(temperature=0.2, model=ollama_model)
    else:
        llm = ChatOpenAI()

    memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)
    conversation_chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=vectorstore.as_retriever(),
        memory=memory
    )
    return conversation_chain

def main():
    load_dotenv()
    st.set_page_config(page_title="Chat with Multiple PDFs", page_icon=":books:")
    
    st.write(css,unsafe_allow_html=True)
    
    if "conversation" not in st.session_state:
        st.session_state.conversation = None
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "text_chunks" not in st.session_state:
        st.session_state.text_chunks = None
    if "analysis_results" not in st.session_state:
        st.session_state.analysis_results = None

    st.header("Chat with Multiple PDFs :books:")

    # Set initial prompt as first message if no conversation and no messages
    if st.session_state.conversation is None and not st.session_state.messages:
        st.session_state.messages = [{'role': 'bot', 'content': 'Hi! Please upload and process your PDFs in the sidebar to start chatting.'}]

    with st.sidebar:
        st.subheader("Your documents")
        PDF_Documents = st.file_uploader("Upload your PDFs here and click on 'Process'", type=["pdf"], accept_multiple_files=True)
        if st.button("Process"):
            with st.spinner("Processing..."):
                # get pdf text
                raw_text = get_pdf_text(PDF_Documents)
                # get the text chunks
                text_chunks = get_text_chunks(raw_text)
                # Store text chunks for AI detection
                st.session_state.text_chunks = text_chunks
                # create the vector store
                try:
                    vectorstore = get_vectorstore(text_chunks)
                except Exception as e:
                    st.error(f"Failed to create vectorstore: {e}")
                    vectorstore = None
                # create conversation chain
                if vectorstore:
                    st.session_state.conversation = get_conversation_chain(vectorstore)
                else:
                    st.session_state.conversation = None

            if st.session_state.conversation:
                st.success("PDFs processed successfully! You can now ask questions.")
            else:
                st.warning("PDFs processed but conversation could not be created. See error message above.")
            # Optionally, update the first message or add a new one
            if st.session_state.messages and st.session_state.messages[0]['content'] == 'Hi! Please upload and process your PDFs in the sidebar to start chatting.':
                st.session_state.messages[0] = {'role': 'bot', 'content': 'Great! Your PDFs are ready. Ask me anything about them.'}
        
        # AI Detection Button - only show if PDFs are processed
        if st.session_state.get("text_chunks"):
            st.divider()
            st.subheader("🔍 AI Content Analysis")
            col1, col2 = st.columns(2)
            with col1:
                if st.button("Analyze", key="analyze_btn"):
                    with st.spinner("Analyzing content for AI-generated text..."):
                        try:
                            st.session_state.analysis_results = analyze_full_document(st.session_state.text_chunks)
                            st.success("✅ Full document analysis complete!")
                        except Exception as e:
                            st.error(f"Analysis failed: {str(e)}")
            with col2:
                if st.button("Clear Analysis", key="clear_btn"):
                    st.session_state.analysis_results = None
                    st.experimental_rerun()

    # Display AI Analysis Results
    if st.session_state.get("analysis_results"):
        st.divider()
        st.subheader("📊 AI Content Detection Results")

        detection = st.session_state.analysis_results.get("detection", {})
        ai_percentage = detection.get("overall_ai_percentage", 0)
        confidence = detection.get("confidence_level", 0)
        sections_analyzed = detection.get("sections_analyzed", "N/A")
        chunks_analyzed = detection.get("chunks_analyzed", "N/A")

        # Display main metrics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("AI Content Score", f"{ai_percentage}%")
        with col2:
            st.metric("Confidence Level", f"{confidence}%")
        with col3:
            st.metric("Chunks Analyzed", f"{chunks_analyzed}")
        with col4:
            if ai_percentage < 30:
                st.metric("Verdict", "✅ Human")
            elif ai_percentage < 70:
                st.metric("Verdict", "⚠️ Mixed")
            else:
                st.metric("Verdict", "🚨 AI-Generated")

        # Coverage info
        st.info(f"✅ **Full Document Coverage**: Analyzed {chunks_analyzed} chunks across {sections_analyzed} sections (100% coverage)")

        # Detailed breakdown
        st.write("**DEEP SCAN ANALYSIS BREAKDOWN:**")
        metric_col1, metric_col2, metric_col3 = st.columns(3)

        with metric_col1:
            linguistic = detection.get("linguistic_analysis", {}).get("linguistic_score", 0)
            st.write(f"Linguistic Patterns: {linguistic}%")
            st.progress(linguistic/100)

        with metric_col2:
            pattern = detection.get("pattern_analysis", {}).get("pattern_score", 0)
            st.write(f"Consistency Patterns: {pattern}%")
            st.progress(pattern/100)

        with metric_col3:
            content = detection.get("content_analysis", {}).get("content_score", 0)
            st.write(f"Content Authenticity: {content}%")
            st.progress(content/100)

        # Detailed findings
        with st.expander("📋 Detailed Analysis Findings"):
            st.write("**Linguistic Analysis:**")
            st.write(detection.get("linguistic_analysis", {}).get("sentence_structure_analysis", "N/A"))
            st.write(detection.get("linguistic_analysis", {}).get("vocabulary_analysis", "N/A"))
            st.write(detection.get("linguistic_analysis", {}).get("coherence_analysis", "N/A"))
            st.write(detection.get("linguistic_analysis", {}).get("authenticity_markers", "N/A"))

            st.divider()
            st.write("**Pattern Analysis:**")
            st.write(detection.get("pattern_analysis", {}).get("consistency_findings", "N/A"))
            st.write(detection.get("pattern_analysis", {}).get("generation_artifacts", "N/A"))
            st.write(detection.get("pattern_analysis", {}).get("statistical_anomalies", "N/A"))

            st.divider()
            st.write("**Content Analysis:**")
            st.write(detection.get("content_analysis", {}).get("specificity_analysis", "N/A"))
            st.write(detection.get("content_analysis", {}).get("originality_assessment", "N/A"))
            st.write(detection.get("content_analysis", {}).get("engagement_analysis", "N/A"))

        # Show humanized version if AI content was detected
        humanized = st.session_state.analysis_results.get("humanized_version")
        attempts = st.session_state.analysis_results.get("humanization_attempts", [])

        if humanized or attempts:
            st.divider()
            st.subheader("📝 Professional Human Version (Iterative)")

        if attempts:
            with st.expander("Humanization Attempts (click to view each pass)"):
                for a in attempts:
                    p = a.get("pass")
                    ai_score = a.get("ai_score")
                    temp = a.get("temperature")
                    intensity = a.get("intensity")
                    text = a.get("text")

                    st.markdown(f"**Attempt {p} — AI Score:** {ai_score}%  — **Temp:** {temp} — **Intensity:** {intensity}")
                    with st.expander(f"Show text for attempt {p}"):
                        st.write(text)
                        # Download as TXT
                        st.download_button(label=f"📥 Download Attempt {p} (TXT)", data=text, file_name=f"humanized_attempt_{p}.txt", mime="text/plain")
                        # Download as PDF
                        if REPORTLAB_AVAILABLE:
                            pdf_bytes = text_to_pdf_bytes(text, title=f"Humanized Attempt {p}")
                            st.download_button(label=f"📥 Download Attempt {p} (PDF)", data=pdf_bytes, file_name=f"humanized_attempt_{p}.pdf", mime="application/pdf")
                        else:
                            st.write("PDF download unavailable (reportlab not installed)")
            # Final humanized version (if present)
            if humanized:
                st.divider()
                st.subheader("✅ Final Humanized Version")
                st.write(humanized)
                col1, col2 = st.columns(2)
                with col1:
                    st.download_button(
                        label="📥 Download Final Human Version (TXT)",
                        data=humanized,
                        file_name="humanized_content_final.txt",
                        mime="text/plain"
                    )
                # also provide PDF
                if REPORTLAB_AVAILABLE:
                    pdf_final = text_to_pdf_bytes(humanized, title="Final Humanized Version")
                    with col2:
                        st.download_button(
                            label="📥 Download Final Human Version (PDF)",
                            data=pdf_final,
                            file_name="humanized_content_final.pdf",
                            mime="application/pdf"
                        )
                else:
                    with col2:
                        st.write("PDF download unavailable")

            # Show final detection if available
            final_detection = st.session_state.analysis_results.get("final_detection")
            if final_detection:
                fd_score = final_detection.get("overall_ai_percentage", "N/A")
                fd_conf = final_detection.get("confidence_level", "N/A")
                st.info(f"Final detection AI score: {fd_score}% — Confidence: {fd_conf}%")

    # Display conversation history
    for msg in st.session_state.messages:
        with st.chat_message(msg['role']):
            st.markdown(msg['content'])

    # Input at the bottom
    if prompt := st.chat_input("Ask a question about your PDFs:"):
        if st.session_state.conversation:
            # Add user message to history
            st.session_state.messages.append({'role': 'user', 'content': prompt})
            # Get bot response
            response = st.session_state.conversation({'question': prompt})
            # Add bot response to history
            st.session_state.messages.append({'role': 'bot', 'content': response['answer']})
            # Rerun to update display
            st.rerun()
        else:
            st.warning("Please upload and process your PDFs first.")

if __name__ == "__main__":
    main()
