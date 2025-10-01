import streamlit as st
from dotenv import load_dotenv
from PyPDF2 import PdfReader
from langchain.text_splitter import CharacterTextSplitter
from langchain.embeddings import OpenAIEmbeddings, HuggingFaceInstructEmbeddings
from langchain.vectorstores import FAISS
from langchain_openai import ChatOpenAI
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationalRetrievalChain
from htmltemplats import css,user_message_template, bot_message_template, display_conversation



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
    embeddings = OpenAIEmbeddings()
    # embeddings = HuggingFaceInstructEmbeddings(model_name="hkunlp/instructor-xl")
    vectorstore = FAISS.from_texts(texts=text_chunks, embedding=embeddings)
    return vectorstore

def get_conversation_chain(vectorstore):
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
                # create the vector store
                vectorstore = get_vectorstore(text_chunks)
                # create conversation chain
                st.session_state.conversation = get_conversation_chain(vectorstore)
            st.success("PDFs processed successfully! You can now ask questions.")
            # Optionally, update the first message or add a new one
            if st.session_state.messages and st.session_state.messages[0]['content'] == 'Hi! Please upload and process your PDFs in the sidebar to start chatting.':
                st.session_state.messages[0] = {'role': 'bot', 'content': 'Great! Your PDFs are ready. Ask me anything about them.'}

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
