import streamlit as st
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re
from datetime import datetime

st.set_page_config(
    page_title="Gold Support Assistant",
    page_icon="\U0001f3e6",
    layout="centered",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@400;600;700&family=Inter:wght@300;400;500;600&display=swap');
    * { font-family: 'Inter', sans-serif; }
    h1, h2, h3 { font-family: 'Playfair Display', serif; }

    .stApp {
        background: linear-gradient(135deg, #0a0a0a 0%, #111111 100%);
    }

    .main-header {
        text-align: center;
        padding: 1.5rem 0 0.5rem 0;
        background: linear-gradient(180deg, #1a1a1a 0%, transparent 100%);
        border-bottom: 1px solid rgba(212, 175, 55, 0.15);
        margin-bottom: 1rem;
    }

    .main-header h1 {
        font-size: 2.4rem;
        font-weight: 700;
        background: linear-gradient(135deg, #FFD700 0%, #D4AF37 40%, #C5A028 70%, #FFD700 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin: 0;
        letter-spacing: 1px;
    }

    .main-header p {
        color: #8a8a8a;
        font-size: 0.85rem;
        margin-top: 0.2rem;
    }

    .chat-container {
        max-width: 800px;
        margin: 0 auto;
        padding: 0 1rem;
    }

    .user-msg {
        background: linear-gradient(135deg, #1a1a1a, #222);
        border: 1px solid rgba(212, 175, 55, 0.2);
        border-radius: 18px 18px 4px 18px;
        padding: 0.8rem 1.2rem;
        margin: 0.5rem 0 0.5rem auto;
        max-width: 80%;
        color: #FFD700;
        font-size: 0.9rem;
        text-align: right;
    }

    .bot-msg {
        background: linear-gradient(135deg, #111, #1a1a1a);
        border: 1px solid rgba(212, 175, 55, 0.1);
        border-radius: 18px 18px 18px 4px;
        padding: 0.8rem 1.2rem;
        margin: 0.5rem auto 0.5rem 0;
        max-width: 80%;
        color: #ddd;
        font-size: 0.9rem;
    }

    .bot-msg .header {
        color: #D4AF37;
        font-weight: 600;
        font-size: 0.8rem;
        margin-bottom: 0.4rem;
    }

    .confidence-badge {
        display: inline-block;
        font-size: 0.65rem;
        padding: 0.15rem 0.5rem;
        border-radius: 8px;
        margin-top: 0.4rem;
    }

    .confidence-high { background: rgba(0, 200, 83, 0.15); color: #00c853; }
    .confidence-medium { background: rgba(212, 175, 55, 0.15); color: #D4AF37; }
    .confidence-low { background: rgba(255, 23, 68, 0.15); color: #ff1744; }

    .stTextInput input {
        background: #1a1a1a !important;
        border: 1px solid rgba(212, 175, 55, 0.2) !important;
        border-radius: 12px !important;
        color: #FFD700 !important;
        font-size: 0.9rem !important;
    }

    .stTextInput input:focus {
        border-color: #FFD700 !important;
        box-shadow: 0 0 15px rgba(212, 175, 55, 0.1) !important;
    }

    .stButton button {
        background: linear-gradient(135deg, #D4AF37, #C5A028) !important;
        color: #0a0a0a !important;
        font-weight: 600 !important;
        border: none !important;
        border-radius: 12px !important;
        height: 48px !important;
    }

    .stButton button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 4px 20px rgba(212, 175, 55, 0.3) !important;
    }

    .stSpinner > div {
        border-color: #D4AF37 !important;
    }

    .suggestion-chip {
        display: inline-block;
        background: rgba(212, 175, 55, 0.1);
        border: 1px solid rgba(212, 175, 55, 0.2);
        border-radius: 16px;
        padding: 0.35rem 0.9rem;
        margin: 0.2rem;
        color: #D4AF37;
        font-size: 0.8rem;
        cursor: pointer;
        transition: all 0.2s;
    }

    .suggestion-chip:hover {
        background: rgba(212, 175, 55, 0.2);
        border-color: #FFD700;
    }

    .stats-bar {
        display: flex;
        justify-content: center;
        gap: 2rem;
        padding: 0.5rem;
        color: #8a8a8a;
        font-size: 0.75rem;
    }

    .stats-bar span { color: #D4AF37; font-weight: 600; }

    footer { display: none; }
</style>
""", unsafe_allow_html=True)

KNOWLEDGE_BASE = [
    {
        "query": "What is digital gold",
        "response": "Digital gold is a form of gold investment where you buy and sell gold online without physical delivery. Each unit represents actual gold stored securely in vaults. Platforms like SafeGold allow you to buy, sell, and accumulate gold digitally starting from as low as Re. 1.",
        "tags": ["digital gold", "what is", "explain", "about", "meaning", "definition", "digital"]
    },
    {
        "query": "How to buy digital gold",
        "response": "To buy digital gold: 1) Sign up on a platform like SafeGold. 2) Complete your KYC verification. 3) Add funds via UPI, net banking, or card. 4) Select the amount of gold you want to purchase. 5) Confirm the transaction. Gold is credited to your digital vault instantly.",
        "tags": ["buy", "purchase", "how to buy", "invest", "add gold"]
    },
    {
        "query": "How to sell digital gold",
        "response": "Selling digital gold is simple: 1) Login to your account. 2) Go to your gold holdings. 3) Enter the amount of gold to sell. 4) Choose your payout method (bank account/UPI). 5) Confirm the sell. The amount is credited within 24-48 hours. SafeGold processes sell orders at live market rates.",
        "tags": ["sell", "redeem", "withdraw", "cash out", "liquidate"]
    },
    {
        "query": "Is digital gold safe",
        "response": "Yes, digital gold is safe when using reputed platforms. Your gold is stored in insured vaults by trusted partners. Platforms like SafeGold are regulated and backed by the World Gold Council. Gold purity of 99.9% (24K) is guaranteed. Always use platforms with transparent storage and audit mechanisms.",
        "tags": ["safe", "secure", "security", "risk", "trust", "reliable", "insured"]
    },
    {
        "query": "What is the purity of digital gold",
        "response": "Digital gold is typically 99.9% pure (24K or 999.9 purity). This is the highest purity level available for gold investment. Some platforms also offer 22K (91.67% purity) options. SafeGold guarantees 24K gold with LBMA-certified refiners.",
        "tags": ["purity", "24k", "22k", "karat", "999", "hallmark", "quality"]
    },
    {
        "query": "What is the minimum investment amount",
        "response": "Digital gold platforms allow you to start with very small amounts. SafeGold allows investments starting from just Re. 1. This makes it accessible for anyone to start building their gold savings. There is no upper limit on how much you can invest.",
        "tags": ["minimum", "amount", "start", "lowest", "re 1", "one rupee", "small"]
    },
    {
        "query": "How is digital gold priced",
        "response": "Digital gold prices are based on international gold rates (24K) and the current USD-INR exchange rate. The price updates in real-time during market hours. SafeGold uses live LBMA rates to ensure fair pricing with transparent markups.",
        "tags": ["price", "rate", "cost", "pricing", "how priced", "market rate"]
    },
    {
        "query": "What are the charges or fees",
        "response": "Digital gold platforms typically charge: 1) Making charges - usually 0-3% on purchase. 2) GST - 3% on purchase (India). 3) Storage fees - often free for first year, then nominal. 4) No charges for selling. SafeGold offers transparent fee structure with no hidden costs.",
        "tags": ["charges", "fees", "gst", "tax", "cost", "expense", "commission"]
    },
    {
        "query": "Can I get physical delivery of gold",
        "response": "Yes, many digital gold platforms offer physical delivery for holdings above a certain threshold (typically 5-10 grams). You can request delivery of coins or bars. SafeGold provides physical delivery options with 24K certified gold. Delivery charges may apply.",
        "tags": ["delivery", "physical", "coin", "bar", "receive", "home delivery"]
    },
    {
        "query": "Is digital gold taxable",
        "response": "Yes, digital gold is subject to capital gains tax in India. If held for less than 3 years, gains are treated as short-term and added to your income. If held for over 3 years, gains qualify as long-term with 20% indexation benefit. GST of 3% is applicable at purchase. Consult a tax advisor for your situation.",
        "tags": ["tax", "gst", "income tax", "capital gains", "ltcg", "stcg", "indexation"]
    },
    {
        "query": "How is digital gold different from gold ETFs or mutual funds",
        "response": "Key differences: 1) Digital gold represents actual physical gold, while ETFs track gold prices via paper. 2) Digital gold can be converted to physical gold; ETFs are redeemed for cash. 3) Minimum investment is Re. 1 for digital gold vs units for ETFs. 4) Digital gold has no exit load; some funds have exit loads. 5) Digital gold is simpler for small savers.",
        "tags": ["etf", "mutual fund", "difference", "vs", "compare", "which is better", "sgb"]
    },
    {
        "query": "Who can invest in digital gold",
        "response": "Any Indian resident above 18 years with valid KYC documents (Aadhaar, PAN) can invest. NRIs can also invest on some platforms. Minors can invest through guardian accounts. SafeGold supports all eligible residents with a simple online KYC process.",
        "tags": ["who can", "eligible", "nri", "minor", "kyc", "requirements", "account"]
    },
    {
        "query": "How to store gold securely",
        "response": "When you buy digital gold, it is stored in secure, insured vaults by custodians like MMTC-PAMP or Brink's. Your gold is allocated to you specifically (not pooled). Regular audits ensure gold matches liabilities. SafeGold partners with trusted vaulting partners for maximum security.",
        "tags": ["storage", "vault", "custodian", "where stored", "secure", "safekeeping"]
    },
    {
        "query": "What is SafeGold",
        "response": "SafeGold is India's largest digital gold platform with 81+ million customers and 100+ distribution partners across India, Thailand, and UAE. Backed by the World Gold Council and investors like Beenext and Pravega. Revenue of over Rs. 11,000 cr in FY25. Featured in Financial Times' fastest-growing APAC startups.",
        "tags": ["safegold", "company", "platform", "about safegold", "who are you"]
    },
    {
        "query": "What are the benefits of investing in digital gold",
        "response": "Key benefits: 1) Low entry barrier - start with Re. 1. 2) 24K guaranteed purity. 3) No storage worries. 4) High liquidity - buy/sell anytime. 5) Protection against inflation. 6) Portfolio diversification. 7) Easy to track via app. 8) Can convert to physical gold. 9) Transparent pricing. 10) No making charges on purchases.",
        "tags": ["benefits", "advantages", "why invest", "good investment", "pros"]
    },
    {
        "query": "Can I gift digital gold",
        "response": "Yes! Digital gold makes an excellent gift for any occasion. Most platforms offer gift features where you can purchase gold and send it to someone via link or directly to their account. SafeGold offers digital gold gifting for weddings, festivals, and special occasions.",
        "tags": ["gift", "festival", "diwali", "wedding", "occasion", "share"]
    },
    {
        "query": "How to check gold rate today",
        "response": "The current 24K gold rate is updated live on the dashboard above. Rates fluctuate based on international markets. You can also check historical trends and set price alerts. SafeGold provides real-time rates with transparent pricing.",
        "tags": ["today rate", "current rate", "gold rate", "check price", "live rate"]
    },
    {
        "query": "What documents are needed for KYC",
        "response": "For KYC verification you need: 1) Aadhaar Card. 2) PAN Card. 3) Bank account details. 4) Recent photograph. The process is fully online and takes about 5-10 minutes. SafeGold uses secure e-KYC verification.",
        "tags": ["kyc", "documents", "verification", "aadhaar", "pan", "required"]
    },
    {
        "query": "Can I do SIP in digital gold",
        "response": "Yes! Many platforms offer Systematic Investment Plans (SIP) for gold. You can set up daily, weekly, or monthly auto-investments. This helps average out the purchase price over time. SafeGold offers recurring buy options starting from as low as Re. 1 per day.",
        "tags": ["sip", "recurring", "monthly", "systematic", "auto invest"]
    },
    {
        "query": "How to contact support",
        "response": "You can reach SafeGold support through: 1) In-app chat support. 2) Email at support@safegold.com. 3) Phone support available during business hours. 4) Help center with FAQs. I'm here to help with basic queries too!",
        "tags": ["contact", "support", "help", "phone", "email", "reach", "call"]
    },
    {
        "query": "What is the lock-in period for digital gold",
        "response": "There is NO lock-in period for digital gold. You can buy and sell anytime during market hours. Your gold is completely liquid. This makes it different from Sovereign Gold Bonds (SGBs) which have an 8-year tenor, or fixed deposits with lock-ins.",
        "tags": ["lock in", "lockin", "lock", "withdrawal", "restriction", "period", "tenure"]
    },
    {
        "query": "Tell me about gold investment",
        "response": "Gold is one of the most trusted investments globally. In India, gold has delivered 10-12% annual returns over the long term. Investment options include: digital gold, gold ETFs, Sovereign Gold Bonds (SGBs), gold mutual funds, and physical gold. Digital gold is the most convenient with zero storage worry and high liquidity.",
        "tags": ["investment", "invest", "gold investment", "returns", "portfolio"]
    },
    {
        "query": "What is the current gold price in India",
        "response": "The gold price varies by purity and currency rates. 24K gold is priced based on international LBMA rates converted to INR. 22K gold is approximately 91.67% of the 24K rate. Prices update in real-time during market hours. Check the current rate displayed on the dashboard.",
        "tags": ["india price", "inr", "rupees", "indian price", "local rate"]
    },
    {
        "query": "Is digital gold better than physical gold",
        "response": "Digital gold offers several advantages over physical gold: 1) No purity concerns - guaranteed 99.9%. 2) No storage risk or locker charges. 3) Easier to buy/sell in small quantities. 4) Better liquidity. 5) No making charges. 6) Can track price anytime. However, physical gold has emotional/cultural value for jewelry.",
        "tags": ["physical vs digital", "better", "compare physical", "digital better"]
    },
    {
        "query": "What happens if the platform shuts down",
        "response": "Reputed digital gold platforms store gold with independent custodians. Your gold is legally allocated to you and held in trust. Even if the platform shuts down, your gold remains safe with the custodian and can be claimed. SafeGold stores gold with regulated partners and regular audits are conducted.",
        "tags": ["shut down", "bankrupt", "close", "safe if", "protect", "guaranteed"]
    },
    {
        "query": "How to track gold investment performance",
        "response": "You can track your gold investment through: 1) Platform dashboard showing your holdings and current value. 2) Historical price charts. 3) Daily P&L updates. 4) Investment reports. 5) Price alerts. I recommend checking your portfolio weekly to track performance against your goals.",
        "tags": ["track", "portfolio", "performance", "returns", "profit", "holding"]
    },
    {
        "query": "What are market timings for digital gold",
        "response": "Digital gold can be bought and sold 24/7 on most platforms. However, prices during non-market hours may be based on the last traded price or futures pricing. Live pricing typically follows international market hours (Monday-Friday). Weekend transactions are processed at opening rates on Monday.",
        "tags": ["market timing", "hours", "trading hours", "weekend", "24/7", "holiday"]
    },
    {
        "query": "Hello",
        "response": "Hello! Welcome to the Gold Support Assistant. I can help you with digital gold investments, SafeGold platform queries, pricing, and more. What would you like to know?",
        "tags": ["hello", "hi", "hey", "greetings", "namaste"]
    },
    {
        "query": "Thanks",
        "response": "You're welcome! If you have any more questions about digital gold or SafeGold, feel free to ask. Happy investing! \U0001f3e6",
        "tags": ["thanks", "thank you", "thankyou", "appreciate", "gratitude"]
    },
]

SUGGESTIONS = [
    "What is digital gold?",
    "How to buy digital gold?",
    "Current gold rate?",
    "Is digital gold safe?",
    "What are the charges?",
    "What is SafeGold?",
]

@st.cache_resource
def load_nlp_engine():
    texts = [item["query"] for item in KNOWLEDGE_BASE]
    all_tags = []
    for item in KNOWLEDGE_BASE:
        all_tags.append(" ".join(item["tags"]))

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 3),
        max_features=5000,
        stop_words="english"
    )

    combined_texts = [f"{t} {' '.join(k['tags'])}" for t, k in zip(texts, KNOWLEDGE_BASE)]
    tfidf_matrix = vectorizer.fit_transform(combined_texts)

    return vectorizer, tfidf_matrix

vectorizer, tfidf_matrix = load_nlp_engine()

def find_best_response(user_query):
    query_vec = vectorizer.transform([user_query.lower()])
    similarities = cosine_similarity(query_vec, tfidf_matrix).flatten()
    best_idx = np.argmax(similarities)
    best_score = similarities[best_idx]

    return best_idx, best_score

def get_confidence_label(score):
    if score >= 0.35:
        return "high", "Confidence: High"
    elif score >= 0.15:
        return "medium", "Confidence: Medium"
    else:
        return "low", "Confidence: Low"

st.markdown("""
<div class="main-header">
    <h1>GOLD SUPPORT ASSISTANT</h1>
    <p>AI-Powered Customer Support for Digital Gold Investments</p>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div style="text-align:center;color:#8a8a8a;font-size:0.8rem;margin-bottom:0.5rem;">
    Try asking about: <span style="color:#D4AF37;">digital gold</span> &bull;
    <span style="color:#D4AF37;">buying/selling</span> &bull;
    <span style="color:#D4AF37;">purity</span> &bull;
    <span style="color:#D4AF37;">SafeGold</span> &bull;
    <span style="color:#D4AF37;">tax & charges</span>
</div>
""", unsafe_allow_html=True)

if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hello! I'm your Gold Support Assistant. Ask me anything about digital gold investments, SafeGold, pricing, or how to get started!"}
    ]

if "query_count" not in st.session_state:
    st.session_state.query_count = 0

st.markdown('<div class="chat-container">', unsafe_allow_html=True)

for msg in st.session_state.messages:
    if msg["role"] == "user":
        st.markdown(f'<div class="user-msg">{msg["content"]}</div>', unsafe_allow_html=True)
    else:
        parts = msg["content"].rsplit("|||CONFIDENCE|||", 1)
        content = parts[0]
        conf_info = parts[1] if len(parts) > 1 else None

        html = f'<div class="bot-msg">'
        html += f'<div class="header">\U0001f3e6 Gold Assistant</div>'
        html += f'<div>{content}</div>'
        if conf_info:
            conf_parts = conf_info.split("|||")
            conf_level = conf_parts[0]
            conf_label = conf_parts[1]
            html += f'<div class="confidence-badge confidence-{conf_level}">{conf_label}</div>'
        html += '</div>'
        st.markdown(html, unsafe_allow_html=True)

st.markdown("</div>", unsafe_allow_html=True)

st.markdown("""
<div style="text-align:center;margin:0.8rem 0;">
    <div style="color:#666;font-size:0.7rem;margin-bottom:0.3rem;">QUICK QUESTIONS</div>
""", unsafe_allow_html=True)

sug_cols = st.columns(3)
for i, sug in enumerate(SUGGESTIONS):
    with sug_cols[i % 3]:
        if st.button(sug, key=f"sug_{i}", use_container_width=True):
            st.session_state.messages.append({"role": "user", "content": sug})

            idx, score = find_best_response(sug)
            confidence_level, confidence_label = get_confidence_label(score)

            if score >= 0.12:
                response = KNOWLEDGE_BASE[idx]["response"]
            else:
                response = "I'm not sure about that. Could you rephrase? I can help with topics like digital gold investment, buying/selling, pricing, SafeGold platform, purity, taxes, and storage."

            response_with_conf = f"{response}|||CONFIDENCE|||{confidence_level}|||{confidence_label}"
            st.session_state.messages.append({"role": "assistant", "content": response_with_conf})
            st.session_state.query_count += 1
            st.rerun()

st.markdown("</div>", unsafe_allow_html=True)

st.markdown("""
<div style="display:flex;gap:0.5rem;align-items:center;margin:0.5rem 0;">
""", unsafe_allow_html=True)
col_input, col_send = st.columns([5, 1])
with col_input:
    user_input = st.text_input(
        "Type your question...",
        placeholder="Ask about digital gold, SafeGold, pricing...",
        label_visibility="collapsed",
        key="user_input"
    )
with col_send:
    send_clicked = st.button("Send \u27f6", use_container_width=True)

if (send_clicked or user_input) and user_input.strip():
    query = user_input.strip()

    st.session_state.messages.append({"role": "user", "content": query})

    idx, score = find_best_response(query)
    confidence_level, confidence_label = get_confidence_label(score)

    if score >= 0.12:
        response = KNOWLEDGE_BASE[idx]["response"]
    else:
        response = "I'm not sure about that. Could you rephrase? I can help with topics like digital gold investment, buying/selling, pricing, SafeGold platform, purity, taxes, and storage."

    response_with_conf = f"{response}|||CONFIDENCE|||{confidence_level}|||{confidence_label}"
    st.session_state.messages.append({"role": "assistant", "content": response_with_conf})
    st.session_state.query_count += 1
    st.rerun()

st.markdown("<br>", unsafe_allow_html=True)

_, stat_col, _ = st.columns([1, 2, 1])
with stat_col:
    knowledge_size = len(KNOWLEDGE_BASE)
    st.markdown(f"""
    <div class="stats-bar">
        <div>Queries Answered: <span>{st.session_state.query_count}</span></div>
        <div>Knowledge Base: <span>{knowledge_size} topics</span></div>
        <div>NLP Engine: <span>TF-IDF + Cosine</span></div>
    </div>
    """, unsafe_allow_html=True)

    col_clr, col_info = st.columns(2)
    with col_clr:
        if st.button(" Clear Chat", use_container_width=True):
            st.session_state.messages = [
                {"role": "assistant", "content": "Hello! I'm your Gold Support Assistant. Ask me anything about digital gold investments, SafeGold, pricing, or how to get started!"}
            ]
            st.session_state.query_count = 0
            st.rerun()
    with col_info:
        st.markdown(f"""
        <div style="text-align:center;">
            <div style="color:#666;font-size:0.7rem;padding:0.5rem 0;">
                Built with Python + scikit-learn TF-IDF
            </div>
        </div>
        """, unsafe_allow_html=True)
