import os
import uuid
import streamlit as st
from dotenv import load_dotenv

from config import config, logger
from utils import (
    validate_video_id, validate_query, sanitize_input, 
    fetch_transcript_safe, log_user_action, get_video_info
)
from rag_pipeline import RAGManager


def ensure_api_key() -> bool:
    """Ensure Google API key is available"""
    # Load from .env file
    load_dotenv()
    
    # Check Streamlit secrets first
    try:
        if hasattr(st, 'secrets') and hasattr(st.secrets, 'secrets'):
            api_key = st.secrets.secrets.get('GOOGLE_API_KEY')
            if api_key:
                os.environ["GOOGLE_API_KEY"] = api_key
                return True
    except:
        pass
    
    # Check environment variable
    api_key = os.environ.get("GOOGLE_API_KEY", "").strip()
    
    # If no key found, show error and stop
    if not api_key:
        st.error("🔑 Google Gemini API key not found. Please check your configuration.")
        st.stop()
    
    return bool(api_key)

def initialize_session():
    """Initialize session state"""
    if 'session_id' not in st.session_state:
        st.session_state.session_id = str(uuid.uuid4())
    
    if 'rag_manager' not in st.session_state:
        # Get API key from secrets or environment
        api_key = None
        try:
            if hasattr(st, 'secrets') and hasattr(st.secrets, 'secrets'):
                api_key = st.secrets.secrets.get('GOOGLE_API_KEY')
        except:
            pass
        
        if not api_key:
            api_key = os.environ.get("GOOGLE_API_KEY", None)
        
        st.session_state.rag_manager = RAGManager(api_key)

def render_sidebar():
    """Render sidebar with app info and settings"""
    with st.sidebar:
        st.markdown("## 🎬 YouTube RAG Chatbot")
        st.markdown(f"**Version:** {config.app_version}")
        
        st.markdown("---")
        st.markdown("### 📊 Session Info")
        st.info(f"Session: {st.session_state.session_id[:8]}...")
        
        if st.session_state.rag_manager.is_video_loaded():
            video_id = st.session_state.rag_manager.get_current_video_id()
            st.success(f"✅ Video loaded: {video_id}")
            
            video_info = get_video_info(video_id)
            st.markdown(f"[Watch on YouTube]({video_info['url']})")
        else:
            st.warning("No video loaded")
        
        st.markdown("---")
        st.markdown("### ⚙️ Settings")
        
        # Model settings
        with st.expander("Model Configuration"):
            st.text(f"Chat Model: {config.model.chat_model}")
            st.text(f"Embedding Model: {config.model.embedding_model}")
            st.text(f"Temperature: {config.model.temperature}")
        
        # Performance settings
        with st.expander("Performance"):
            st.text(f"Chunk Size: {config.rag.chunk_size}")
            st.text(f"Retrieval K: {config.rag.retrieval_k}")
            st.text(f"Rate Limit: {config.security.rate_limit_per_minute}/min")

def render_video_input():
    """Render video input form"""
    st.markdown("### 📹 Load YouTube Video")
    
    with st.form("video_form"):
        col1, col2 = st.columns([3, 1])
        
        with col1:
            video_id = st.text_input(
                "YouTube Video ID",
                value="Gfr50f6ZBvo",
                placeholder="e.g., dQw4w9WgXcQ",
                help="Enter only the video ID, not the full URL"
            ).strip()
        
        with col2:
            submitted = st.form_submit_button("🚀 Load", use_container_width=True)
    
    if submitted:
        if not video_id:
            st.error("Please enter a video ID")
            return
        
        # Validate video ID
        if not validate_video_id(video_id):
            st.error("Invalid video ID format. Please enter a valid 11-character YouTube video ID.")
            return
        
        # Sanitize input
        video_id = sanitize_input(video_id)
        
        with st.spinner("🔄 Fetching transcript and building index..."):
            try:
                # Fetch transcript
                transcript = fetch_transcript_safe(video_id)
                
                # Load into RAG manager
                success = st.session_state.rag_manager.load_video(video_id, transcript)
                
                if success:
                    st.success("✅ Video loaded successfully! You can now ask questions.")
                    log_user_action("video_loaded", {"video_id": video_id})
                else:
                    st.error("Failed to load video into RAG system")
                    
            except Exception as e:
                st.error(f"❌ Error: {str(e)}")
                logger.error(f"Failed to load video {video_id}: {str(e)}")

def render_question_input():
    """Render question input and processing"""
    st.markdown("### 💬 Sumit Question")
    
    if not st.session_state.rag_manager.is_video_loaded():
        st.warning("Please load a video first before asking questions.")
        return
    
    # Question input
    question = st.text_area(
        "Your question",
        placeholder="What is discussed about DeepMind in this video?",
        height=100,
        help=f"Maximum {config.rag.max_query_length} characters"
    )
    
    col1, col2, col3 = st.columns([1, 1, 2])
    
    with col1:
        ask_button = st.button("🤔 Sumit Question", use_container_width=True)
    
    with col2:
        clear_button = st.button("🗑️ Clear", use_container_width=True)
    
    if clear_button:
        st.rerun()
    
    if ask_button:
        if not question.strip():
            st.error("Please enter a question")
            return
        
        # Validate and sanitize question
        if not validate_query(question):
            st.error(f"Invalid question. Please keep it under {config.rag.max_query_length} characters and avoid special characters.")
            return
        
        question = sanitize_input(question)
        
        with st.spinner("🧠 Thinking..."):
            try:
                # Process question
                answer, context = st.session_state.rag_manager.ask_question(question)
                
                # Display answer
                st.markdown("### 💡 Answer")
                st.write(answer)
                
                # Display context
                with st.expander("📄 Retrieved Context"):
                    if context:
                        for i, doc in enumerate(context, 1):
                            st.markdown(f"**Chunk {i}**")
                            st.write(doc.page_content)
                            st.markdown("---")
                    else:
                        st.write("No context retrieved")
                
                # Log successful query
                log_user_action("question_answered", {
                    "question_length": len(question),
                    "answer_length": len(answer),
                    "context_chunks": len(context)
                })
                
            except Exception as e:
                st.error(f"❌ Error processing question: {str(e)}")
                logger.error(f"Failed to process question: {str(e)}")

def main():
    """Main application function"""
    # Page configuration
    st.set_page_config(
        page_title="YouTube RAG Chatbot",
        page_icon="🎬",
        layout="centered",
        initial_sidebar_state="collapsed"
    )
    
    # Initialize session
    initialize_session()
    
    # Check API key (will stop if not found)
    ensure_api_key()
    
    # Simple, clean interface
    st.title("🎬 YouTube RAG Chatbot")
    st.markdown("Ask questions about any YouTube video using AI-powered transcript analysis")
    
    # Video ID Input Section
    st.markdown("### 📹 YouTube Video ID")
    video_id = st.text_input(
        "Enter YouTube Video ID",
        placeholder="e.g., Gfr50f6ZBvo",
        help="Enter only the video ID, not the full URL"
    )
    
    # Load Video Button
    if st.button("🚀 Load Video", type="primary", use_container_width=True):
        if not video_id:
            st.error("Please enter a video ID")
        else:
            # Validate video ID
            if not validate_video_id(video_id):
                st.error("Invalid video ID format. Please enter a valid 11-character YouTube video ID.")
            else:
                # Sanitize input
                video_id = sanitize_input(video_id)
                
                with st.spinner("🔄 Fetching transcript and building index..."):
                    try:
                        # Fetch transcript
                        transcript = fetch_transcript_safe(video_id)
                        
                        # Load into RAG manager
                        success = st.session_state.rag_manager.load_video(video_id, transcript)
                        
                        if success:
                            st.success("✅ Video loaded successfully! You can now ask questions below.")
                            log_user_action("video_loaded", {"video_id": video_id})
                            st.session_state.video_loaded = True
                        else:
                            st.error("Failed to load video into RAG system")
                            
                    except Exception as e:
                        st.error(f"❌ Error: {str(e)}")
                        logger.error(f"Failed to load video {video_id}: {str(e)}")
    
    st.divider()
    
    # Question Section
    st.markdown("### 💬 Ask Questions")
    
    if not st.session_state.rag_manager.is_video_loaded():
        st.info("👆 Please load a video first before asking questions.")
    else:
        # Question input
        question = st.text_area(
            "Your question about the video",
            placeholder="What is discussed about DeepMind in this video?",
            height=100
        )
        
        # Ask Button
        if st.button("🤔 Ask Question", type="primary", use_container_width=True):
            if not question.strip():
                st.error("Please enter a question")
            else:
                # Validate and sanitize question
                if not validate_query(question):
                    st.error(f"Invalid question. Please keep it under {config.rag.max_query_length} characters.")
                else:
                    question = sanitize_input(question)
                    
                    with st.spinner("🧠 Thinking..."):
                        try:
                            # Process question
                            answer, context = st.session_state.rag_manager.ask_question(question)
                            
                            # Display answer
                            st.markdown("### 💡 Answer")
                            st.write(answer)
                            
                            # Display context
                            with st.expander("📄 Retrieved Context"):
                                if context:
                                    for i, doc in enumerate(context, 1):
                                        st.markdown(f"**Chunk {i}**")
                                        st.write(doc.page_content)
                                        st.markdown("---")
                                else:
                                    st.write("No context retrieved")
                            
                            # Log successful query
                            log_user_action("question_answered", {
                                "question_length": len(question),
                                "answer_length": len(answer),
                                "context_chunks": len(context)
                            })
                            
                        except Exception as e:
                            st.error(f"❌ Error processing question: {str(e)}")
                            logger.error(f"Failed to process question: {str(e)}")
    
    # Footer
    st.markdown("---")
    st.markdown("<div style='text-align: center; color: #666;'>Powered by Google Gemini AI</div>", 
                unsafe_allow_html=True)


if __name__ == "__main__":
    main()


