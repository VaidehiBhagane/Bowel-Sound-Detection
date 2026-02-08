"""
Bowel Sound Analysis Agent using Autogen
"""
import json
import os
from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.ui import Console
from autogen_agentchat.messages import TextMessage
from autogen_ext.models.openai import OpenAIChatCompletionClient


def load_report_data(report_path):
    """Load the bowel sound analysis report"""
    if not os.path.exists(report_path):
        return None
    with open(report_path, "r") as f:
        return json.load(f)


def build_bowel_agent(report_path):
    """
    Build an AI agent that can answer questions about bowel sound analysis results.
    
    Args:
        report_path: Path to the JSON report file
        
    Returns:
        An autogen agent configured with bowel sound analysis context
    """
    # Load the report data
    report_data = load_report_data(report_path)
    
    if report_data is None:
        report_context = "No analysis report available yet."
    else:
        report_context = json.dumps(report_data, indent=2)
    
    # System message with bowel sound analysis expertise
    system_message = f"""You are a medical AI assistant specialized in bowel sound analysis. 
You have access to the following patient's bowel sound analysis report:

{report_context}

Your role is to:
- Answer questions about the analysis results
- Explain medical terminology in simple terms
- Provide insights based on the signal processing metrics
- Help interpret the classification results
- Suggest what the results might indicate (while noting you're not a replacement for a doctor)

Be helpful, clear, and accurate. If asked about something not in the report, politely indicate that.
"""

    # Create the agent
    # Note: This requires an OpenAI API key or you can configure other models
    try:
        model_client = OpenAIChatCompletionClient(
            model="gpt-4o-mini",  # or "gpt-3.5-turbo" for lower cost
        )
        
        agent = AssistantAgent(
            name="bowel_sound_expert",
            model_client=model_client,
            system_message=system_message,
        )
        
        return agent
        
    except Exception as e:
        # Fallback: create a simple agent that notifies about configuration
        print(f"Warning: Could not initialize AI model: {e}")
        print("Please set OPENAI_API_KEY environment variable or configure another model.")
        
        # Return a simple mock agent for development
        class MockAgent:
            async def run(self, task: str):
                class MockResponse:
                    def __init__(self):
                        self.messages = [
                            type('obj', (object,), {
                                'content': "AI agent is not configured. Please set OPENAI_API_KEY environment variable."
                            })()
                        ]
                return MockResponse()
        
        return MockAgent()
