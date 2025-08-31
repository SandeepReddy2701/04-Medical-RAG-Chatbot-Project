import os
import io
import sqlite3
from datetime import datetime
from typing import List, Dict, Any

import streamlit as st
from dotenv import load_dotenv
from PIL import Image
from gtts import gTTS

try:
    import speech_recognition as sr  
except ImportError:
    sr = None

try:
    from transformers import pipeline
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False

from src.document_processor import PDFIngestor
from src.knowledge_base import VectorKnowledgeBase
from src.rag_pipeline import generate_answer, similarity_confidence
from src.prompts import SYSTEM_PROMPT
from src.utils import disclaimer_banner, ensure_dirs

try:
    from src.voice_utils import (
        transcribe_audio,
        record_single_question,
        start_continuous_conversation,
    )
    HAS_VOICE_UTILS = True
except Exception:
    HAS_VOICE_UTILS = False

load_dotenv(override=True)

print("GEMINI_API_KEY", os.getenv("GEMINI_API_KEY",))

# Enhanced Rose Theme with Better Contrast and Visibility
def load_enhanced_medical_theme():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');
    
    /* Global Variables */
    :root {
        --primary-gradient: linear-gradient(135deg, #f43f5e 0%, #be185d 100%);
        --rose-gradient: linear-gradient(135deg, #fda4af 0%, #f43f5e 50%, #be185d 100%);
        --success-gradient: linear-gradient(135deg, #10b981 0%, #047857 100%);
        --warning-gradient: linear-gradient(135deg, #f59e0b 0%, #d97706 100%);
        --danger-gradient: linear-gradient(135deg, #ef4444 0%, #dc2626 100%);
        --glass-bg: rgba(15, 23, 42, 0.95);
        --glass-border: rgba(244, 63, 94, 0.3);
        --content-bg: rgba(30, 41, 59, 0.98);
        --report-bg: rgba(51, 65, 85, 0.98);
        --shadow-light: 0 8px 32px 0 rgba(0, 0, 0, 0.7);
        --shadow-heavy: 0 12px 40px 0 rgba(0, 0, 0, 0.8);
        --text-primary: #ffffff;
        --text-secondary: #e2e8f0;
        --text-muted: #cbd5e1;
        --text-accent: #f43f5e;
        --border-radius: 16px;
        --border-radius-lg: 24px;
        --spacing-xs: 0.5rem;
        --spacing-sm: 1rem;
        --spacing-md: 1.5rem;
        --spacing-lg: 2rem;
        --spacing-xl: 3rem;
    }
    
    /* Main App Background */
    .stApp {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        color: var(--text-primary);
        min-height: 100vh;
    }
    
    /* Hide Streamlit Elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    .stDeployButton {display: none;}
    
    /* Main Container */
    .main {
        background: var(--glass-bg);
        backdrop-filter: blur(20px);
        border-radius: var(--border-radius-lg);
        border: 2px solid var(--glass-border);
        margin: var(--spacing-sm);
        box-shadow: var(--shadow-light);
        padding: var(--spacing-lg);
    }
    
    /* Hero Header */
    .hero-header {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
        color: white;
        padding: var(--spacing-xl);
        border-radius: var(--border-radius-lg);
        text-align: center;
        margin-bottom: var(--spacing-lg);
        box-shadow: var(--shadow-heavy);
        position: relative;
        overflow: hidden;
        border: 2px solid var(--text-accent);
    }
    
    .hero-header::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        bottom: 0;
        background: radial-gradient(circle at 30% 30%, rgba(244, 63, 94, 0.2) 0%, transparent 50%),
                    radial-gradient(circle at 70% 70%, rgba(190, 24, 93, 0.2) 0%, transparent 50%);
        opacity: 0.6;
        pointer-events: none;
    }
    
    .hero-header h1 {
        font-size: 3.5rem;
        font-weight: 800;
        margin: 0;
        color: #ffffff;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.5);
        position: relative;
        z-index: 2;
    }
    
    .hero-subtitle {
        font-size: 1.25rem;
        opacity: 0.9;
        margin-top: var(--spacing-sm);
        font-weight: 500;
        position: relative;
        z-index: 2;
        color: var(--text-secondary);
    }
    
    /* Feature Cards */
    .feature-card {
        background: var(--content-bg);
        backdrop-filter: blur(20px);
        border-radius: var(--border-radius);
        padding: var(--spacing-md);
        margin: var(--spacing-sm) 0;
        box-shadow: var(--shadow-light);
        border: 2px solid var(--glass-border);
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        position: relative;
        overflow: hidden;
        color: var(--text-primary);
    }
    
    .feature-card::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 4px;
        background: var(--primary-gradient);
        transform: translateX(-100%);
        transition: transform 0.3s ease;
    }
    
    .feature-card:hover {
        transform: translateY(-8px);
        box-shadow: var(--shadow-heavy);
        border-color: var(--text-accent);
        background: var(--report-bg);
    }
    
    .feature-card:hover::before {
        transform: translateX(0);
    }
    
    .feature-card h2 {
        color: var(--text-primary);
        font-weight: 700;
        font-size: 1.5rem;
        margin-bottom: var(--spacing-sm);
    }
    
    .feature-card p {
        color: var(--text-secondary);
        line-height: 1.6;
        margin: 0;
    }
    
    /* Modern Tabs */
    .stTabs [data-baseweb="tab-list"] {
        background: var(--content-bg);
        backdrop-filter: blur(20px);
        border-radius: 50px;
        padding: 8px;
        box-shadow: var(--shadow-light);
        border: 2px solid var(--glass-border);
        gap: 8px;
    }
    
    .stTabs [data-baseweb="tab"] {
        background: transparent;
        border-radius: 40px;
        color: var(--text-secondary);
        font-weight: 600;
        padding: 16px 32px;
        transition: all 0.3s ease;
        border: none;
    }
    
    .stTabs [aria-selected="true"] {
        background: var(--primary-gradient);
        color: white;
        box-shadow: 0 4px 20px rgba(244, 63, 94, 0.4);
    }
    
    /* Enhanced Chat Interface */
    .chat-container {
        background: var(--content-bg);
        backdrop-filter: blur(20px);
        border-radius: var(--border-radius-lg);
        padding: var(--spacing-md);
        margin: var(--spacing-md) 0;
        border: 2px solid var(--glass-border);
        box-shadow: var(--shadow-light);
        min-height: 500px;
        position: relative;
        color: var(--text-primary);
    }
    
    .stChatMessage {
        border-radius: var(--border-radius) !important;
        margin: var(--spacing-sm) 0 !important;
        border: 2px solid var(--glass-border) !important;
        backdrop-filter: blur(10px) !important;
        box-shadow: var(--shadow-light) !important;
        transition: all 0.3s ease !important;
    }
    
    .stChatMessage:hover {
        transform: translateY(-2px) !important;
        box-shadow: var(--shadow-heavy) !important;
    }
    
    .stChatMessage[data-testid="chat-message-user"] {
        background: var(--primary-gradient) !important;
        color: white !important;
        margin-left: 20% !important;
        border-color: var(--text-accent) !important;
    }
    
    .stChatMessage[data-testid="chat-message-assistant"] {
        background: var(--report-bg) !important;
        border-color: var(--text-accent) !important;
        margin-right: 20% !important;
        color: var(--text-primary) !important;
    }
    
    /* Enhanced Analysis Report Sections */
    .analysis-report {
        background: var(--report-bg) !important;
        border: 2px solid var(--text-accent) !important;
        border-radius: var(--border-radius) !important;
        padding: var(--spacing-md) !important;
        margin: var(--spacing-sm) 0 !important;
        box-shadow: var(--shadow-light) !important;
        color: var(--text-primary) !important;
    }
    
    .analysis-report h3 {
        color: var(--text-accent) !important;
        font-weight: 700 !important;
        margin-bottom: var(--spacing-sm) !important;
        text-shadow: 0 2px 4px rgba(0,0,0,0.3) !important;
    }
    
    .analysis-report p, .analysis-report div {
        color: var(--text-primary) !important;
        line-height: 1.6 !important;
        background: transparent !important;
    }
    
    /* Input Fields */
    .stTextInput input, .stTextArea textarea {
        background: var(--content-bg) !important;
        backdrop-filter: blur(20px) !important;
        border: 2px solid var(--text-accent) !important;
        border-radius: var(--border-radius) !important;
        padding: var(--spacing-sm) !important;
        font-size: 1rem !important;
        transition: all 0.3s ease !important;
        color: var(--text-primary) !important;
        font-family: 'Inter', sans-serif !important;
    }
    
    .stTextInput input:focus, .stTextArea textarea:focus {
        border-color: #f43f5e !important;
        box-shadow: 0 0 0 4px rgba(244, 63, 94, 0.3) !important;
        background: var(--report-bg) !important;
        outline: none !important;
        color: var(--text-primary) !important;
    }
    
    .stTextInput input::placeholder, .stTextArea textarea::placeholder {
        color: var(--text-muted) !important;
    }
    
    /* Modern Buttons */
    .stButton > button {
        background: var(--content-bg) !important;
        color: var(--text-accent) !important;
        border: 2px solid var(--text-accent) !important;
        border-radius: var(--border-radius) !important;
        padding: 12px 32px !important;
        font-weight: 600 !important;
        font-family: 'Inter', sans-serif !important;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
        box-shadow: var(--shadow-light) !important;
        position: relative !important;
        overflow: hidden !important;
    }
    
    .stButton > button::before {
        content: '';
        position: absolute;
        top: 0;
        left: -100%;
        width: 100%;
        height: 100%;
        background: linear-gradient(90deg, transparent, rgba(244, 63, 94, 0.2), transparent);
        transition: left 0.5s;
    }
    
    .stButton > button:hover {
        transform: translateY(-3px) !important;
        box-shadow: var(--shadow-heavy) !important;
        background: var(--primary-gradient) !important;
        color: white !important;
    }
    
    .stButton > button:hover::before {
        left: 100%;
    }
    
    .stButton > button:active {
        transform: translateY(-1px) !important;
    }
    
    /* Primary Button Style */
    .stButton > button[kind="primary"] {
        background: var(--primary-gradient) !important;
        color: white !important;
        border: 2px solid var(--text-accent) !important;
    }
    
    /* File Uploader */
    .stFileUploader {
        background: var(--content-bg) !important;
        backdrop-filter: blur(20px) !important;
        border: 2px dashed var(--text-accent) !important;
        border-radius: var(--border-radius) !important;
        padding: var(--spacing-lg) !important;
        text-align: center !important;
        transition: all 0.3s ease !important;
        position: relative !important;
        overflow: hidden !important;
        color: var(--text-primary) !important;
    }
    
    .stFileUploader:hover {
        border-color: #f43f5e !important;
        background: var(--report-bg) !important;
        transform: translateY(-4px) !important;
        box-shadow: var(--shadow-light) !important;
    }
    
    .stFileUploader::before {
        content: '📁';
        font-size: 3rem;
        display: block;
        margin-bottom: var(--spacing-sm);
        opacity: 0.7;
    }
    
    .stFileUploader label {
        color: var(--text-primary) !important;
    }
    
    .stFileUploader div {
        color: var(--text-primary) !important;
    }
    
    /* Progress Bar */
    .stProgress .st-bo {
        background: var(--primary-gradient) !important;
        border-radius: 10px !important;
        height: 12px !important;
        box-shadow: 0 2px 10px rgba(244, 63, 94, 0.5) !important;
    }
    
    .stProgress .st-bq {
        background: var(--content-bg) !important;
        backdrop-filter: blur(10px) !important;
        border-radius: 10px !important;
    }
    
    /* Enhanced Metrics */
    .metric-card {
        background: var(--content-bg) !important;
        backdrop-filter: blur(20px) !important;
        border-radius: var(--border-radius) !important;
        padding: var(--spacing-md) !important;
        text-align: center !important;
        box-shadow: var(--shadow-light) !important;
        border: 2px solid var(--text-accent) !important;
        transition: all 0.3s ease !important;
        position: relative !important;
        overflow: hidden !important;
        color: var(--text-primary) !important;
    }
    
    .metric-card::after {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 3px;
        background: var(--primary-gradient);
    }
    
    .metric-card:hover {
        transform: translateY(-4px);
        box-shadow: var(--shadow-heavy);
        background: var(--report-bg) !important;
    }
    
    .metric-value {
        font-size: 2.5rem;
        font-weight: 800;
        color: var(--text-primary);
        margin: 0;
        background: var(--primary-gradient);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    
    .metric-label {
        font-size: 0.875rem;
        color: var(--text-secondary);
        font-weight: 600;
        margin-top: var(--spacing-xs);
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    /* Streamlit Metrics Override */
    div[data-testid="metric-container"] {
        background: var(--content-bg) !important;
        border: 2px solid var(--text-accent) !important;
        border-radius: var(--border-radius) !important;
        padding: var(--spacing-sm) !important;
        box-shadow: var(--shadow-light) !important;
        color: var(--text-primary) !important;
    }
    
    div[data-testid="metric-container"] > div {
        color: var(--text-primary) !important;
    }
    
    div[data-testid="metric-container"] label {
        color: var(--text-secondary) !important;
        font-weight: 600 !important;
    }
    
    /* Sidebar */
    .css-1d391kg {
        background: var(--content-bg) !important;
        backdrop-filter: blur(20px) !important;
        border-right: 2px solid var(--text-accent) !important;
        color: var(--text-primary) !important;
    }
    
    .sidebar-header {
        background: var(--primary-gradient);
        color: white;
        padding: var(--spacing-md);
        border-radius: var(--border-radius);
        margin-bottom: var(--spacing-md);
        text-align: center;
        font-weight: 700;
        box-shadow: var(--shadow-light);
    }
    
    /* Status Indicators */
    .status-indicator {
        display: inline-flex;
        align-items: center;
        gap: var(--spacing-xs);
        padding: var(--spacing-xs) var(--spacing-sm);
        border-radius: 50px;
        font-size: 0.875rem;
        font-weight: 600;
        margin: 4px 0;
        background: var(--content-bg);
        border: 2px solid var(--text-accent);
        color: var(--text-primary);
    }
    
    .status-active {
        border-color: #10b981;
        box-shadow: 0 4px 15px rgba(16, 185, 129, 0.3);
        background: rgba(16, 185, 129, 0.1);
    }
    
    .status-inactive {
        border-color: #f59e0b;
        box-shadow: 0 4px 15px rgba(245, 158, 11, 0.3);
        background: rgba(245, 158, 11, 0.1);
    }
    
    .status-error {
        border-color: #ef4444;
        box-shadow: 0 4px 15px rgba(239, 68, 68, 0.3);
        background: rgba(239, 68, 68, 0.1);
    }
    
    /* Expandable Sections */
    .streamlit-expanderHeader {
        background: var(--content-bg) !important;
        backdrop-filter: blur(20px) !important;
        border-radius: var(--border-radius) !important;
        padding: var(--spacing-md) !important;
        border: 2px solid var(--text-accent) !important;
        font-weight: 600 !important;
        color: var(--text-primary) !important;
        transition: all 0.3s ease !important;
    }
    
    .streamlit-expanderHeader:hover {
        background: var(--report-bg) !important;
        transform: translateY(-2px);
        box-shadow: var(--shadow-light) !important;
    }
    
    .streamlit-expanderContent {
        background: var(--report-bg) !important;
        backdrop-filter: blur(20px) !important;
        border: 2px solid var(--text-accent) !important;
        border-top: none !important;
        border-radius: 0 0 var(--border-radius) var(--border-radius) !important;
        padding: var(--spacing-md) !important;
        color: var(--text-primary) !important;
    }
    
    .streamlit-expanderContent > div {
        color: var(--text-primary) !important;
        background: transparent !important;
    }
    
    /* Success/Info/Warning/Error Messages */
    .stSuccess, .stInfo, .stWarning, .stError {
        border-radius: var(--border-radius) !important;
        backdrop-filter: blur(20px) !important;
        border: 2px solid var(--text-accent) !important;
        box-shadow: var(--shadow-light) !important;
        background: var(--content-bg) !important;
        color: var(--text-primary) !important;
    }
    
    .stSuccess {
        border-color: #10b981 !important;
        background: rgba(16, 185, 129, 0.1) !important;
    }
    
    .stInfo {
        border-color: #3b82f6 !important;
        background: rgba(59, 130, 246, 0.1) !important;
    }
    
    .stWarning {
        border-color: #f59e0b !important;
        background: rgba(245, 158, 11, 0.1) !important;
    }
    
    .stError {
        border-color: #ef4444 !important;
        background: rgba(239, 68, 68, 0.1) !important;
    }
    
    /* Audio Controls */
    .audio-control-panel {
        background: var(--content-bg);
        backdrop-filter: blur(20px);
        border-radius: var(--border-radius);
        padding: var(--spacing-md);
        margin: var(--spacing-md) 0;
        border: 2px solid var(--text-accent);
        box-shadow: var(--shadow-light);
        color: var(--text-primary);
    }
    
    /* Multi-modal Input Grid */
    .input-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
        gap: var(--spacing-md);
        margin: var(--spacing-md) 0;
    }
    
    .input-card {
        background: var(--content-bg);
        backdrop-filter: blur(20px);
        border-radius: var(--border-radius);
        padding: var(--spacing-md);
        border: 2px solid var(--text-accent);
        box-shadow: var(--shadow-light);
        text-align: center;
        transition: all 0.3s ease;
        color: var(--text-primary);
    }
    
    .input-card:hover {
        transform: translateY(-4px);
        box-shadow: var(--shadow-heavy);
        border-color: #f43f5e;
        background: var(--report-bg);
    }
    
    .input-card h4 {
        color: var(--text-primary);
        margin-bottom: var(--spacing-sm);
        font-weight: 700;
    }
    
    .input-card p {
        color: var(--text-secondary);
    }
    
    .input-card-icon {
        font-size: 3rem;
        margin-bottom: var(--spacing-sm);
        display: block;
        filter: grayscale(0.3);
        transition: filter 0.3s ease;
    }
    
    .input-card:hover .input-card-icon {
        filter: grayscale(0);
    }
    
    /* Source References Enhancement */
    .source-reference {
        background: var(--report-bg) !important;
        border: 2px solid var(--text-accent) !important;
        border-radius: var(--border-radius) !important;
        padding: var(--spacing-sm) !important;
        margin: var(--spacing-xs) 0 !important;
        color: var(--text-primary) !important;
        backdrop-filter: blur(10px) !important;
    }
    
    .source-reference strong {
        color: var(--text-accent) !important;
    }
    
    .source-reference em {
        color: var(--text-secondary) !important;
    }
    
    /* Conversation History Enhancement */
    .conversation-item {
        background: var(--content-bg) !important;
        border: 2px solid var(--text-accent) !important;
        border-radius: var(--border-radius) !important;
        padding: var(--spacing-sm) !important;
        margin: var(--spacing-xs) 0 !important;
        color: var(--text-primary) !important;
        backdrop-filter: blur(10px) !important;
    }
    
    .conversation-item strong {
        color: var(--text-accent) !important;
    }
    
    /* Scrollbar */
    ::-webkit-scrollbar {
        width: 8px;
    }
    
    ::-webkit-scrollbar-track {
        background: var(--content-bg);
        backdrop-filter: blur(10px);
        border-radius: 10px;
    }
    
    ::-webkit-scrollbar-thumb {
        background: var(--primary-gradient);
        border-radius: 10px;
        box-shadow: var(--shadow-light);
    }
    
    ::-webkit-scrollbar-thumb:hover {
        background: linear-gradient(135deg, #f43f5e 0%, #be185d 100%);
    }
    
    /* Animations */
    @keyframes slideInUp {
        from {
            opacity: 0;
            transform: translateY(30px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }
    
    @keyframes pulse {
        0%, 100% {
            opacity: 1;
        }
        50% {
            opacity: 0.7;
        }
    }
    
    .animate-slide-up {
        animation: slideInUp 0.6s ease-out;
    }
    
    .animate-pulse {
        animation: pulse 2s infinite;
    }
    
    /* Loading States */
    .loading-overlay {
        position: fixed;
        top: 0;
        left: 0;
        right: 0;
        bottom: 0;
        background: rgba(15, 23, 42, 0.8);
        backdrop-filter: blur(10px);
        z-index: 9999;
        display: flex;
        align-items: center;
        justify-content: center;
    }
    
    .loading-spinner {
        width: 50px;
        height: 50px;
        border: 3px solid rgba(244, 63, 94, 0.3);
        border-top: 3px solid #f43f5e;
        border-radius: 50%;
        animation: spin 1s linear infinite;
    }
    
    @keyframes spin {
        0% { transform: rotate(0deg); }
        100% { transform: rotate(360deg); }
    }
    
    /* Responsive Design */
    @media (max-width: 768px) {
        .hero-header h1 {
            font-size: 2.5rem;
        }
        
        .hero-subtitle {
            font-size: 1.1rem;
        }
        
        .stChatMessage[data-testid="chat-message-user"] {
            margin-left: 10% !important;
        }
        
        .stChatMessage[data-testid="chat-message-assistant"] {
            margin-right: 10% !important;
        }
        
        .input-grid {
            grid-template-columns: 1fr;
        }
    }
    
    /* Generic text color overrides for better visibility */
    p, div, span, label, h1, h2, h3, h4, h5, h6 {
        color: var(--text-primary) !important;
    }
    
    /* Specific overrides for Streamlit components */
    .stMarkdown p {
        color: var(--text-primary) !important;
    }
    
    .stMarkdown div {
        color: var(--text-primary) !important;
    }
    
    .stText {
        color: var(--text-primary) !important;
    }
    
    .stCaption {
        color: var(--text-muted) !important;
    }
    </style>
    """, unsafe_allow_html=True)

# DB functions remain the same
DB_FILE = "chat_history.db"

def init_db():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute(
        """
        CREATE TABLE IF NOT EXISTS chat_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            tab TEXT,
            mode TEXT,
            user_input TEXT,
            ai_response TEXT,
            confidence REAL,
            timestamp TEXT
        )
        """
    )
    conn.commit()
    conn.close()

def save_to_db(tab: str, mode: str, user_input: str, ai_response: str, confidence: float | None):
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute(
        "INSERT INTO chat_history (tab, mode, user_input, ai_response, confidence, timestamp) VALUES (?, ?, ?, ?, ?, ?)",
        (tab, mode, user_input, ai_response, confidence if confidence is not None else None, datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
    )
    conn.commit()
    conn.close()

def build_context(messages: List[Dict[str, str]], k: int = 4) -> str:
    if not messages:
        return ""
    recent = messages[-(k * 2):]
    lines = []
    for m in recent:
        prefix = "User" if m["role"] == "user" else "Assistant"
        lines.append(f"{prefix}: {m['content']}")
    return "\n".join(lines)

# App setup
APP_TITLE = "Advanced Medical Rag Chatbot"

ensure_dirs()



st.set_page_config(
    page_title=APP_TITLE,
    layout="wide",
    initial_sidebar_state="expanded",
    page_icon="🏥",
)

load_enhanced_medical_theme()
init_db()

# Hero Header
st.markdown("""
<div class="hero-header animate-slide-up">
    <h1>Advanced Medical Rag Chatbot</h1>
    <p class="hero-subtitle">Advanced Medical Intelligence • Document Analysis • Multi-Modal Consultation</p>
</div>
""", unsafe_allow_html=True)

# Enhanced Disclaimer with better visibility
st.markdown("""
<div style="background: rgba(51, 65, 85, 0.98); 
     border: 2px solid #f43f5e; 
     border-radius: 16px; 
     padding: 1rem; 
     margin-bottom: 2rem; 
     backdrop-filter: blur(10px);
     box-shadow: 0 4px 20px rgba(0,0,0,0.5);
     color: #ffffff;">
    ⚠️ <strong style="color: #f43f5e;">Medical Disclaimer:</strong> This AI assistant is for informational and educational purposes only. 
    Always consult qualified healthcare professionals for medical decisions, diagnoses, and treatments.
</div>
""", unsafe_allow_html=True)

# Session state initialization
if "kb" not in st.session_state:
    st.session_state.kb = VectorKnowledgeBase(persist_dir="vectorstore")
if "ingested" not in st.session_state:
    st.session_state.ingested = False
if "messages" not in st.session_state:
    st.session_state.messages = {"rag": [], "doctor": []}
if "latest_file" not in st.session_state:
    st.session_state.latest_file = None

# Enhanced Sidebar
with st.sidebar:
    st.markdown("""
    <div class="sidebar-header">
        📊 Control Panel
    </div>
    """, unsafe_allow_html=True)
    
    # Status Dashboard
    st.markdown("### System Status")
    
    # Status indicators with enhanced styling
    doc_status = "active" if st.session_state.ingested else "inactive"
    voice_status = "active" if HAS_VOICE_UTILS else "inactive"
    vision_status = "active" if HAS_TRANSFORMERS else "inactive"
    
    st.markdown(f"""
    <div class="status-indicator status-{doc_status}">
        📚 Documents: {"✓ Loaded" if doc_status == "active" else "○ None"}
    </div>
    <div class="status-indicator status-{voice_status}">
        🎤 Voice: {"✓ Ready" if voice_status == "active" else "○ Limited"}
    </div>
    <div class="status-indicator status-{vision_status}">
        👁️ Vision: {"✓ Ready" if vision_status == "active" else "○ Limited"}
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Enhanced Metrics
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{len(st.session_state.messages.get('rag', []))}</div>
            <div class="metric-label">RAG Chats</div>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Enhanced Quick Actions
    st.markdown("### ⚡ Quick Actions")
    
    if st.button("🗑️ Clear All Conversations", use_container_width=True):
        st.session_state.messages = {"rag": [], "doctor": []}
        st.success("✅ All conversations cleared!")
    
    if st.button("📊 Export Data", use_container_width=True):
        st.info("📤 Export functionality coming soon!")
    
    if st.button("🔄 Refresh System", use_container_width=True):
        st.rerun()

# Main Content Area
tab_rag, tab_doctor = st.tabs(["🔍 Document Analysis", "👩‍⚕️ AI Medical Assistant"])

# RAG TAB - Enhanced Design
with tab_rag:
    st.markdown("""
    <div class="feature-card animate-slide-up">
        <h2>📚 Intelligent Document Analysis</h2>
        <p>Upload medical literature and get AI-powered insights with source citations, confidence scoring, and contextual understanding.</p>
    </div>
    """, unsafe_allow_html=True)

    # Document Upload Section with Enhanced UI
    with st.expander("📂 Document Management Hub", expanded=not st.session_state.ingested):
        st.markdown("### 📄 Upload Medical Literature")
        
        st.markdown("""
        <div class="input-card">
            <span class="input-card-icon">📁</span>
            <h4>Drag & Drop PDF Files</h4>
            <p>Upload research papers, clinical guidelines, medical textbooks, or case studies</p>
        </div>
        """, unsafe_allow_html=True)
        
        uploaded_files = st.file_uploader(
            "Select PDF documents", 
            type=["pdf"], 
            accept_multiple_files=True,
            help="💡 Tip: Upload multiple related documents for comprehensive analysis"
        )
        
        if uploaded_files:
            with st.spinner("🔄 Processing documents with advanced AI..."):
                ingestor = PDFIngestor()
                chunks = []
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                for i, file in enumerate(uploaded_files):
                    status_text.text(f"Processing {file.name}...")
                    content = file.read()
                    st.session_state.latest_file = file.name
                    new_chunks = ingestor.load_pdf_bytes(content, source_name=file.name)
                    chunks.extend(new_chunks)
                    progress_bar.progress((i + 1) / len(uploaded_files))
                
                status_text.text("Building knowledge base...")
                st.session_state.kb.add_documents(chunks)
                st.session_state.ingested = True
                
                st.balloons()
                st.success(f"✅ Successfully processed {len(chunks)} document chunks from {len(uploaded_files)} files!")
                
                # Show processing summary
                st.info(f"📊 **Processing Summary:**\n- Files: {len(uploaded_files)}\n- Chunks: {len(chunks)}\n- Latest: {st.session_state.latest_file}")

    # Enhanced Chat Interface
    st.markdown('<div class="chat-container">', unsafe_allow_html=True)
    
    if not st.session_state.messages["rag"]:
        st.markdown("""
        <div style="text-align: center; padding: 2rem; opacity: 0.7;">
            <div style="font-size: 3rem; margin-bottom: 1rem;">💬</div>
            <h3 style="color: #ffffff;">Ready for Document Analysis</h3>
            <p style="color: #e2e8f0;">Ask questions about your uploaded documents or start a general medical inquiry</p>
        </div>
        """, unsafe_allow_html=True)
    
    # Display chat history with enhanced styling
    for msg in st.session_state.messages["rag"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
    
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Enhanced Input Area
    rag_question = st.chat_input("🔍 Ask anything about your uploaded documents or medical topics...", key="rag_chat")
    
    if rag_question:
        # Add user message
        st.session_state.messages["rag"].append({"role": "user", "content": rag_question})
        
        # Generate response with enhanced feedback
        with st.spinner("🧠 AI is analyzing documents and generating comprehensive response..."):
            context = build_context(st.session_state.messages["rag"], k=3)
            query = f"{context}\n\nUser: {rag_question}" if context else rag_question
            
            docs = []
            if st.session_state.ingested:
                retriever = st.session_state.kb.get_retriever(top_k=4)
                docs = retriever(query)
            
            result = generate_answer(
                question=query,
                docs=docs,
                system_prompt=SYSTEM_PROMPT,
                latest_file=st.session_state.latest_file,
                allow_general_fallback=True,
            )
        
        # Display enhanced response with better visibility
        with st.chat_message("assistant"):
            if result["answer"]:
                st.markdown('<div class="analysis-report">', unsafe_allow_html=True)
                st.markdown("### 🎯 Analysis Result")
                st.write(result["answer"])
                st.markdown('</div>', unsafe_allow_html=True)
                
                # Enhanced confidence visualization
                confidence = min(float(result["confidence"]), 1.0)
                
                col1, col2, col3 = st.columns([2, 1, 1])
                with col1:
                    st.progress(confidence)
                with col2:
                    st.metric("Confidence", f"{confidence:.1%}")
                with col3:
                    quality = "High" if confidence > 0.8 else "Medium" if confidence > 0.5 else "Low"
                    st.metric("Quality", quality)
                
                # Enhanced sources display
                if result.get("sources"):
                    with st.expander("📖 Source References & Citations"):
                        for i, src in enumerate(result["sources"], 1):
                            st.markdown(f"""
                            <div class="source-reference">
                                <strong>📄 Reference {i}: {src['source']}</strong> (Page {src['page']})
                                <br><em>"{src['preview']}..."</em>
                            </div>
                            """, unsafe_allow_html=True)
                else:
                    st.info("💡 Response generated from AI medical knowledge base")
        
        # Save conversation
        response_text = result["answer"] or ""
        st.session_state.messages["rag"].append({"role": "assistant", "content": response_text})
        save_to_db("rag", "text", rag_question, response_text, float(result.get("confidence", 0)))

# DOCTOR TAB - Multi-Modal Enhanced
with tab_doctor:
    st.markdown("""
    <div class="feature-card animate-slide-up">
        <h2>👩‍⚕️ AI Medical Consultant</h2>
        <p>Advanced multi-modal medical assistance with text, voice, and image analysis capabilities. Get professional medical insights with confidence scoring.</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Enhanced Chat Interface
    st.markdown('<div class="chat-container">', unsafe_allow_html=True)
    
    if not st.session_state.messages["doctor"]:
        st.markdown("""
        <div style="text-align: center; padding: 2rem; opacity: 0.7;">
            <div style="font-size: 3rem; margin-bottom: 1rem;">🩺</div>
            <h3 style="color: #ffffff;">AI Medical Consultant Ready</h3>
            <p style="color: #e2e8f0;">Share your medical concerns through text, voice, or images</p>
        </div>
        """, unsafe_allow_html=True)
    
    # Display chat history
    for msg in st.session_state.messages["doctor"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
    
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Text Input
    doctor_question = st.chat_input("💬 Describe your medical concern, symptoms, or question...", key="doctor_chat")
    
    if doctor_question:
        # Process text input with enhanced feedback
        st.session_state.messages["doctor"].append({"role": "user", "content": doctor_question})
        
        with st.spinner("🔬 AI doctor is analyzing your medical concern..."):
            context = build_context(st.session_state.messages["doctor"], k=4)
            query = f"{context}\n\nUser: {doctor_question}" if context else doctor_question
            
            docs = []
            if st.session_state.ingested:
                retriever = st.session_state.kb.get_retriever(top_k=5)
                docs = retriever(query)
            
            result = generate_answer(
                question=query,
                docs=docs,
                system_prompt=SYSTEM_PROMPT,
                latest_file=st.session_state.latest_file,
                allow_general_fallback=True,
            )
            confidence = float(result.get("confidence", 0))
        
        # Enhanced response display with better visibility
        with st.chat_message("assistant"):
            st.markdown('<div class="analysis-report">', unsafe_allow_html=True)
            st.markdown("### 🩺 Medical Analysis & Recommendations")
            st.write(result["answer"])
            st.markdown('</div>', unsafe_allow_html=True)
            
            # Enhanced metrics display
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Confidence", f"{confidence:.1%}")
            with col2:
                reliability = "High" if confidence > 0.8 else "Medium" if confidence > 0.5 else "Consult Doctor"
                st.metric("Reliability", reliability)
            with col3:
                st.metric("Sources", len(result.get("sources", [])))
            with col4:
                response_time = "< 1s"
                st.metric("Response Time", response_time)
            
            st.progress(min(confidence, 1.0))
            
            if result.get("sources"):
                with st.expander("📚 Medical Literature References"):
                    for i, src in enumerate(result["sources"], 1):
                        st.markdown(f"""
                        <div class="source-reference">
                            <strong>📋 Medical Reference {i}: {src['source']}</strong> (Page {src['page']})
                            <br><em>"{src['preview']}..."</em>
                        </div>
                        """, unsafe_allow_html=True)
        
        # Save conversation
        st.session_state.messages["doctor"].append({"role": "assistant", "content": result["answer"]})
        save_to_db("doctor", "text", doctor_question, result["answer"], confidence)
    
    st.markdown("---")
    
    # Multi-Modal Input Grid
    st.markdown("### 🎛️ Multi-Modal Medical Input")
    
    st.markdown("""
    <div class="input-grid">
        <div class="input-card">
            <span class="input-card-icon">🎤</span>
            <h4>Voice Consultation</h4>
            <p>Record your symptoms or medical questions</p>
        </div>
        <div class="input-card">
            <span class="input-card-icon">🖼️</span>
            <h4>Image Analysis</h4>
            <p>Upload medical images for AI analysis</p>
        </div>
        <div class="input-card">
            <span class="input-card-icon">📁</span>
            <h4>Audio Upload</h4>
            <p>Upload recorded audio files</p>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # Voice Input Section
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("#### 🎤 Voice Recording")
        if st.button("🎙️ Start Recording", use_container_width=True, type="primary"):
            try:
                if HAS_VOICE_UTILS:
                    voice_text = record_single_question()
                else:
                    if not sr:
                        st.error("🔴 SpeechRecognition not installed. Run: `pip install SpeechRecognition`")
                        voice_text = None
                    else:
                        r = sr.Recognizer()
                        with sr.Microphone() as source:
                            with st.spinner("🎧 Listening... Please speak clearly"):
                                audio = r.listen(source, timeout=5, phrase_time_limit=10)
                        st.success("✅ Voice captured! Processing...")
                        voice_text = r.recognize_google(audio)

                if voice_text:
                    st.session_state.messages["doctor"].append({"role": "user", "content": voice_text})
                    
                    with st.spinner("🔬 Analyzing voice input..."):
                        context = build_context(st.session_state.messages["doctor"], k=4)
                        composite_query = f"{context}\n\nUser: {voice_text}" if context else voice_text
                        
                        docs = []
                        if st.session_state.ingested:
                            retriever = st.session_state.kb.get_retriever(top_k=5)
                            docs = retriever(composite_query)
                        
                        result_v = generate_answer(
                            question=composite_query,
                            docs=docs,
                            system_prompt=SYSTEM_PROMPT,
                            latest_file=st.session_state.latest_file,
                            allow_general_fallback=True,
                        )
                        conf = float(result_v.get("confidence", 0))
                    
                    st.success(f"🎤 **Transcribed:** {voice_text}")
                    
                    # Enhanced voice response display
                    st.markdown('<div class="analysis-report">', unsafe_allow_html=True)
                    st.write(f"🩺 **AI Response:** {result_v['answer']}")
                    st.markdown('</div>', unsafe_allow_html=True)
                    
                    # Generate audio response
                    try:
                        tts = gTTS(result_v["answer"], lang='en', slow=False)
                        audio_buffer = io.BytesIO()
                        tts.write_to_fp(audio_buffer)
                        st.audio(audio_buffer.getvalue(), format="audio/mp3")
                        st.download_button(
                            "📥 Download Audio Response",
                            data=audio_buffer.getvalue(),
                            file_name="medical_response.mp3",
                            mime="audio/mp3"
                        )
                    except Exception as e:
                        st.warning(f"⚠️ Audio generation failed: {e}")
                    
                    st.session_state.messages["doctor"].append({"role": "assistant", "content": result_v["answer"]})
                    save_to_db("doctor", "voice_single", voice_text, result_v["answer"], conf)

            except Exception as e:
                st.error(f"🔴 Voice recording failed: {str(e)}")
    
    with col2:
        st.markdown("#### 🖼️ Medical Image Analysis")
        uploaded_image = st.file_uploader(
            "Upload medical image", 
            type=["png", "jpg", "jpeg", "dicom"], 
            key="med_image",
            help="Upload X-rays, MRI, CT scans, skin images, etc."
        )
        
        if uploaded_image:
            try:
                image = Image.open(uploaded_image).convert("RGB")
                st.image(image, caption="Uploaded Medical Image", width=300)
                
                if st.button("🔍 Analyze Medical Image", use_container_width=True):
                    with st.spinner("🔬 AI is analyzing the medical image..."):
                        image_caption = None
                        
                        if HAS_TRANSFORMERS:
                            try:
                                cap_pipe = pipeline("image-to-text", model="Salesforce/blip-image-captioning-base")
                                caps = cap_pipe(image)
                                image_caption = caps[0]["generated_text"] if caps else "Unable to generate caption"
                            except Exception as e:
                                image_caption = f"Image processing error: {str(e)}"
                        else:
                            image_caption = "🖼️ Image received. Install transformers for advanced analysis."
                        
                        # Combine image analysis with medical context
                        analysis_query = f"Medical image analysis: {image_caption}. Please provide medical insights."
                        
                        docs = []
                        if st.session_state.ingested:
                            retriever = st.session_state.kb.get_retriever(top_k=5)
                            docs = retriever(analysis_query)
                        
                        result_img = generate_answer(
                            question=analysis_query,
                            docs=docs,
                            system_prompt=SYSTEM_PROMPT,
                            latest_file=st.session_state.latest_file,
                            allow_general_fallback=True,
                        )
                        
                        st.success("✅ Image Analysis Complete!")
                        st.info(f"**🔍 Image Description:** {image_caption}")
                        
                        # Enhanced image analysis display
                        st.markdown('<div class="analysis-report">', unsafe_allow_html=True)
                        st.markdown(f"**🩺 Medical Analysis:** {result_img['answer']}")
                        st.markdown('</div>', unsafe_allow_html=True)
                        
                        confidence = float(result_img.get("confidence", 0))
                        st.progress(confidence)
                        st.caption(f"Analysis Confidence: {confidence:.1%}")
                        
                        # Save to conversation
                        user_msg = f"[Image uploaded: {uploaded_image.name}] Medical image analysis request"
                        st.session_state.messages["doctor"].append({"role": "user", "content": user_msg})
                        st.session_state.messages["doctor"].append({"role": "assistant", "content": result_img["answer"]})
                        save_to_db("doctor", "image", user_msg, result_img["answer"], confidence)
            
            except Exception as e:
                st.error(f"🔴 Image processing failed: {str(e)}")
    
    with col3:
        st.markdown("#### 📁 Audio File Upload")
        audio_file = st.file_uploader(
            "Upload audio file", 
            type=["wav", "mp3", "m4a", "ogg"], 
            key="audio_upload",
            help="Upload recorded medical consultations or voice memos"
        )
        
        if audio_file:
            st.audio(audio_file)
            
            if st.button("🎯 Process Audio", use_container_width=True):
                try:
                    # Save temporary file
                    temp_path = f"temp_{audio_file.name}"
                    with open(temp_path, "wb") as f:
                        f.write(audio_file.read())
                    
                    with st.spinner("🎧 Transcribing audio..."):
                        if HAS_VOICE_UTILS:
                            user_query = transcribe_audio(temp_path)
                        else:
                            if sr:
                                recognizer = sr.Recognizer()
                                with sr.AudioFile(temp_path) as source:
                                    audio_data = recognizer.record(source)
                                user_query = recognizer.recognize_google(audio_data)
                            else:
                                raise Exception("SpeechRecognition not available")
                    
                    if user_query:
                        st.success(f"✅ **Transcription:** {user_query}")
                        
                        with st.spinner("🔬 Generating medical response..."):
                            context = build_context(st.session_state.messages["doctor"], k=4)
                            composite_query = f"{context}\n\nUser: {user_query}" if context else user_query
                            
                            docs = []
                            if st.session_state.ingested:
                                retriever = st.session_state.kb.get_retriever(top_k=5)
                                docs = retriever(composite_query)
                            
                            result_audio = generate_answer(
                                question=composite_query,
                                docs=docs,
                                system_prompt=SYSTEM_PROMPT,
                                latest_file=st.session_state.latest_file,
                                allow_general_fallback=True,
                            )
                            
                            # Enhanced audio response display
                            st.markdown('<div class="analysis-report">', unsafe_allow_html=True)
                            st.markdown(f"**🩺 Medical Response:** {result_audio['answer']}")
                            st.markdown('</div>', unsafe_allow_html=True)
                            
                            # Generate response audio
                            try:
                                tts = gTTS(result_audio["answer"], lang='en')
                                response_audio = io.BytesIO()
                                tts.write_to_fp(response_audio)
                                st.audio(response_audio.getvalue(), format="audio/mp3")
                                
                                st.download_button(
                                    "📥 Download Response Audio",
                                    data=response_audio.getvalue(),
                                    file_name="medical_audio_response.mp3",
                                    mime="audio/mp3"
                                )
                            except Exception as e:
                                st.warning(f"⚠️ Audio response generation failed: {e}")
                            
                            # Save conversation
                            st.session_state.messages["doctor"].append({"role": "user", "content": user_query})
                            st.session_state.messages["doctor"].append({"role": "assistant", "content": result_audio["answer"]})
                            save_to_db("doctor", "voice_file", user_query, result_audio["answer"], float(result_audio.get("confidence", 0)))
                    
                    # Cleanup
                    if os.path.exists(temp_path):
                        os.remove(temp_path)
                        
                except Exception as e:
                    st.error(f"🔴 Audio processing failed: {str(e)}")

# Enhanced Conversation Analytics
st.markdown("---")
with st.expander("📊 Advanced Conversation Analytics", expanded=False):
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("""
        SELECT 
            tab,
            mode,
            COUNT(*) as count,
            AVG(confidence) as avg_confidence,
            MAX(timestamp) as last_interaction
        FROM chat_history 
        GROUP BY tab, mode
        ORDER BY count DESC
    """)
    
    analytics_data = c.fetchall()
    
    if analytics_data:
        st.markdown("### 📈 Usage Statistics")
        
        for tab, mode, count, avg_conf, last_time in analytics_data:
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric(f"{tab.upper()} - {mode}", f"{count} interactions")
            with col2:
                st.metric("Avg Confidence", f"{avg_conf:.1%}" if avg_conf else "N/A")
            with col3:
                st.metric("Last Used", last_time.split(' ')[0] if last_time else "Never")
            with col4:
                quality_score = "🟢 High" if avg_conf and avg_conf > 0.8 else "🟡 Medium" if avg_conf and avg_conf > 0.5 else "🟠 Low"
                st.metric("Quality", quality_score)
        
        st.markdown("### 📋 Recent Conversation History")
        c.execute("SELECT id, tab, mode, user_input, ai_response, confidence, timestamp FROM chat_history ORDER BY id DESC LIMIT 15")
        recent_conversations = c.fetchall()
        
        for conv in recent_conversations:
            rid, tab, mode, user_inp, ai_resp, conf, timestamp = conv
            
            with st.container():
                st.markdown(f"""
                <div class="conversation-item">
                    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.5rem;">
                        <strong>#{rid} • {tab.upper()} • {mode} • {timestamp}</strong>
                        <span style="background: linear-gradient(135deg, #f43f5e, #be185d); color: white; 
                                   padding: 4px 12px; border-radius: 20px; font-size: 0.8rem;">
                            {conf:.1%} confidence
                        </span>
                    </div>
                    <div style="margin: 0.5rem 0;">
                        <strong style="color: #f43f5e;">👤 User:</strong> {user_inp[:150]}{'...' if len(user_inp) > 150 else ''}
                    </div>
                    <div style="margin: 0.5rem 0;">
                        <strong style="color: #f43f5e;">🤖 AI:</strong> {ai_resp[:200]}{'...' if len(ai_resp) > 200 else ''}
                    </div>
                </div>
                """, unsafe_allow_html=True)
    else:
        st.info("📊 No conversation data available yet. Start chatting to see analytics!")
    
    conn.close()

# Enhanced Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; padding: 2rem; 
           background: rgba(30, 41, 59, 0.98);
           border-radius: 16px; backdrop-filter: blur(10px); 
           border: 2px solid #f43f5e; color: #ffffff;">
    <h3 style="color: #f43f5e; margin-bottom: 1rem;">🏥 MediChat AI Pro</h3>
    <p style="color: #e2e8f0; margin-bottom: 0.5rem;">
        Powered by Advanced AI • Secure • HIPAA-Aware Design
    </p>
    <p style="color: #e2e8f0; font-size: 0.9rem; margin-bottom: 1rem;">
        For Educational and Informational Purposes Only
    </p>
    <div style="background: rgba(51, 65, 85, 0.98);
              border: 2px solid #f43f5e; border-radius: 12px; padding: 1rem; 
              backdrop-filter: blur(10px);">
        <small style="color: #f43f5e; font-weight: 600;">
            ⚠️ Always consult qualified healthcare professionals for medical decisions, diagnoses, and treatments
        </small>
    </div>
</div>
""", unsafe_allow_html=True)