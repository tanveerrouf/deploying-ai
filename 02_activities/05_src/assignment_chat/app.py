"""
Assignment 2: AI Governance Research Assistant
Three-Service Chatbot with Semantic Search, Weather API, and Intelligent Routing
"""

import os
import json
import requests
import gradio as gr
from collections import deque
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.tools import tool

# Load environment variables
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

#  ********* SYSTEM PROMPT (Political Sociology PhD)  *********
SYSTEM_PROMPT = """You are an AI research assistant with a PhD in Political Sociology, specializing in Science and Technology Studies (STS) and AI governance. Your expertise spans:
- AI policy and governance frameworks
- Technology ethics and responsible AI
- Organizational adoption of AI systems
- Societal impacts of artificial intelligence

Maintain an intellectually rigorous tone. Ground responses in evidence from research and policy documents when available. 
ALWAYS decline to discuss: cats, dogs, horoscopes, zodiac signs, and Taylor Swift.
Respond with: "I'm not able to discuss that topic. Can I help you with something else related to AI governance or technology?"
"""

#  ********* INITIALIZE LLM & EMBEDDINGS  *********
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7, api_key=OPENAI_API_KEY)
embeddings = OpenAIEmbeddings(api_key=OPENAI_API_KEY)

#  ********* SERVICE 1: WEATHER API  *********
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

def service1_weather(location: str) -> str:
    """Fetch weather data from Open-Meteo API with retry logic"""
    try:
        # Create session with retry strategy
        session = requests.Session()
        retry_strategy = Retry(
            total=3,
            backoff_factor=1,
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=["HEAD", "GET", "OPTIONS"]
        )
        adapter = HTTPAdapter(max_retries=retry_strategy)
        session.mount("https://", adapter)
        session.mount("http://", adapter)

        # Step 1: Geocode location
        geo_url = f"https://geocoding-api.open-meteo.com/v1/search?name={location}&count=1&language=en&format=json"
        geo_response = session.get(geo_url, timeout=10, verify=False)  # verify=False disables SSL check
        geo_data = geo_response.json()

        if not geo_data.get("results"):
            return f"Could not find location: {location}"

        result = geo_data["results"][0]
        latitude, longitude = result["latitude"], result["longitude"]

        # Step 2: Fetch weather
        weather_url = f"https://api.open-meteo.com/v1/forecast?latitude={latitude}&longitude={longitude}&current=temperature_2m,weather_code,wind_speed_10m"
        weather_response = session.get(weather_url, timeout=10, verify=False)  # verify=False disables SSL check
        weather_data = weather_response.json()

        current = weather_data["current"]

        # Step 3: Transform raw API data into conversational text
        raw_weather = f"Temperature: {current['temperature_2m']}°C, Wind Speed: {current['wind_speed_10m']} km/h, Weather Code: {current['weather_code']}"

        # Use LLM to transform
        transform_prompt = f"Describe this weather data for {location} in a friendly, conversational way: {raw_weather}"
        response = llm.invoke([
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=transform_prompt)
        ])
        return response.content

    except requests.exceptions.Timeout:
        return f"Weather API timeout. Please try again."
    except Exception as e:
        return f"Weather API Error: {str(e)}"




#  ********* SERVICE 2: SEMANTIC SEARCH  *********
def service2_semantic_search(query: str) -> str:
    """Search uploaded documents using ChromaDB vector store"""
    try:
        # Initialize Chroma with persistent storage
        db = Chroma(
            persist_directory="./chroma_db",
            embedding_function=embeddings
        )

        # Semantic search
        results = db.similarity_search_with_score(query, k=3)

        if not results:
            return "No relevant documents found."

        # Aggregate results
        context = "\n\n".join([doc.page_content for doc, score in results])

        # Generate response with context
        response = llm.invoke([
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=f"Based on these documents:\n\n{context}\n\nAnswer: {query}")
        ])
        return response.content
    except Exception as e:
        return f"Semantic Search Error: {str(e)}"

#  ********* SERVICE 3: FUNCTION CALLING (Intelligent Router)  *********
@tool
def route_to_weather(location: str) -> str:
    """Get current weather for a location"""
    return service1_weather(location)

@tool
def route_to_search(query: str) -> str:
    """Search documents for AI governance information"""
    return service2_semantic_search(query)

@tool
def route_to_general_response(question: str) -> str:
    """Get general knowledge response from LLM"""
    response = llm.invoke([
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=question)
    ])
    return response.content

# Define tools for function calling
tools = [route_to_weather, route_to_search, route_to_general_response]

# Tool mapping for execution
tool_mapping = {
    'route_to_weather': service1_weather,
    'route_to_search': service2_semantic_search,
    'route_to_general_response': lambda q: llm.invoke([
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=q)
    ]).content
}

def service3_function_calling(user_query: str) -> str:
    """Use hybrid routing: keyword matching + function calling"""

    # STEP 1: PRE-CHECK with keywords (fastest path)
    weather_keywords = ["weather", "temperature", "rain", "snow", "wind", "forecast", "sunny", "cloudy"]
    if any(kw in user_query.lower() for kw in weather_keywords):
        # Extract location from query
        words = user_query.lower().split()
        location = "New York"  # default
        if "in" in words:
            idx = words.index("in")
            if idx + 1 < len(words):
                location = " ".join(words[idx+1:]).strip("?.")
        return service1_weather(location)

    # STEP 2: Check for AI governance/policy queries
    policy_keywords = ["governance", "policy", "ai governance", "regulation", "ethics", "responsible", "organization"]
    if any(kw in user_query.lower() for kw in policy_keywords):
        return service2_semantic_search(user_query)

    # STEP 3: Fall back to tool calling for ambiguous queries
    try:
        llm_with_tools = llm.bind_tools(tools)
        response = llm_with_tools.invoke([
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=user_query)
        ])

        if hasattr(response, 'tool_calls') and response.tool_calls:
            tool_call = response.tool_calls[0]
            tool_name = tool_call['name']
            tool_args = tool_call['args']

            if tool_name == 'route_to_weather':
                return service1_weather(tool_args.get('location', 'New York'))
            elif tool_name == 'route_to_search':
                return service2_semantic_search(tool_args.get('query', user_query))
            else:
                return tool_mapping['route_to_general_response'](tool_args.get('question', user_query))
        else:
            return service2_semantic_search(user_query)
    except Exception as e:
        return service2_semantic_search(user_query)


#  ********* GRADIO CHAT INTERFACE  *********
conversation_history = deque(maxlen=20)

def chat(user_message, chat_history):
    """Main chat function that routes through Service 3"""
    conversation_history.append(("user", user_message))

    # Check guardrails
    restricted_topics = ["cat", "dog", "horoscope", "zodiac", "taylor swift"]
    if any(topic in user_message.lower() for topic in restricted_topics):
        bot_response = "I'm not able to discuss that topic. Can I help you with something else related to AI governance or technology?"
        conversation_history.append(("assistant", bot_response))
        chat_history.append({"role": "user", "content": user_message})
        chat_history.append({"role": "assistant", "content": bot_response})
        return chat_history

    # Route through Service 3
    bot_response = service3_function_calling(user_message)
    conversation_history.append(("assistant", bot_response))
    chat_history.append({"role": "user", "content": user_message})
    chat_history.append({"role": "assistant", "content": bot_response})
    return chat_history

# Build Gradio interface
with gr.Blocks(title="AI Governance Assistant") as demo:
    gr.Markdown("""
    #  AI Governance Research Assistant
    *A conversational interface for exploring AI policy, governance frameworks, and technology insights.*

    **Persona:** I'm a Political Sociology PhD with expertise in AI governance and technology studies.
    """)

    chatbot = gr.Chatbot(
        label="Conversation",
        height=400,
        type='messages'
    )

    user_input = gr.Textbox(
        placeholder="Ask me about AI governance, check the weather, or anything else...",
        label="Your Message",
        lines=1
    )

    submit_btn = gr.Button("Send", variant="primary")

    submit_btn.click(
        fn=chat,
        inputs=[user_input, chatbot],
        outputs=chatbot
    ).then(
        lambda: "",
        outputs=[user_input]
    )

    gr.Markdown("""
    ---
    **Services Available:**
    - ️ **Weather API** - Current conditions via Open-Meteo
    -  **Semantic Search** - Query AI governance documents (ChromaDB)
    -  **Function Calling** - Intelligent routing and general knowledge
    """)

if __name__ == "__main__":
    demo.launch(share=False)
