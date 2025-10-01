import streamlit as st

css = """
<style>
.chat-message {
    padding: 10px;
    border-radius: 10px;
    margin: 5px 0;
    color: #fff; /* White text for visibility on dark backgrounds */
}
.chat-message.user {

    text-align: right;
}
.chat-message.bot {
    text-align: left;
}
</style>
"""

def user_message_template(message):
    """
    Generates HTML template for a user message.

    Args:
        message (str): The user's message content.

    Returns:
        str: HTML string for the user message.
    """
    return f"""
    <div class="chat-message user">
        <strong>You:</strong> {message}
    </div>
    """

def bot_message_template(message):
    """
    Generates HTML template for a bot message.

    Args:
        message (str): The bot's message content.

    Returns:
        str: HTML string for the bot message.
    """
    return f"""
    <div class="chat-message bot">
        <strong>Bot:</strong> {message}
    </div>
    """

def display_conversation(conversation_history):
    """
    Displays the conversation history using HTML templates.

    Args:
        conversation_history (list): List of dictionaries with 'role' and 'content' keys.
    """
    for msg in conversation_history:
        if msg['role'] == 'user':
            st.markdown(user_message_template(msg['content']), unsafe_allow_html=True)
        elif msg['role'] == 'bot':
            st.markdown(bot_message_template(msg['content']), unsafe_allow_html=True)