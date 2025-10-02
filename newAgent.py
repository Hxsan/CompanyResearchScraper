import streamlit as st
import os
import json
import re
import time
import requests
from dotenv import load_dotenv
from google import genai
from google.genai import types
from apify_client import ApifyClient
from urllib.parse import urlparse
from pyairtable import Api
from sendgrid import SendGridAPIClient
from sendgrid.helpers.mail import Mail, Email, To, Content

load_dotenv()

# -------------------- TOOLS FUNCTIONS --------------------

def search_company_urls(company_name: str, num_results: int = 5):
    """
    Searches for company URLs using Serper.dev API.
    Returns dict with status and list of URLs.
    """
    try:
        api_key = os.environ.get('SERPER_API_KEY')
        url = "https://google.serper.dev/search"
        
        payload = {
            "q": f"{company_name} official website",
            "num": num_results
        }
        
        headers = {
            'X-API-KEY': api_key,
            'Content-Type': 'application/json'
        }
        
        response = requests.post(url, json=payload, headers=headers)
        response.raise_for_status()
        
        data = response.json()
        
        urls = []
        if "organic" in data:
            for result in data["organic"][:num_results]:
                link = result.get("link", "")
                if link:
                    urls.append(link)
        
        return {
            "status": "success",
            "urls": urls,
            "count": len(urls)
        }
        
    except Exception as e:
        return {
            "status": "error",
            "error": str(e),
            "urls": []
        }

def scrape_website(url: str, max_pages: int = 15):
    """
    Scrape a URL using Apify's Website Content Crawler.
    Crawls 2 URLs deep and 15 pages max

    Includes relevant links (links that have the same base URL) and
    disregards irrelevant pages

    Returns dict with status and scraped content.
    """
    try:
        api_token = os.environ.get('APIFY_API_TOKEN')
        client = ApifyClient(api_token)
        
        parsed_url = urlparse(url)
        base_domain = f"{parsed_url.scheme}://{parsed_url.netloc}"
        
        run_input = {
            "startUrls": [{"url": url}],
            "maxCrawlDepth": 2,
            "maxCrawlPages": max_pages,
            "crawlerType": "cheerio",
            "includeUrlGlobs": [f"{base_domain}/*"],
            "excludeUrlGlobs": [
                "*/login*", "*/signin*", "*/signup*", "*/register*",
                "*/cart*", "*/checkout*", "*/account*", "*/privacy*",
                "*/terms*", "*/cookie*", "*/legal*", "*?*", "*/search*",
                "*/blog/*", "*/news/*"
            ],
            "linkSelector": "a[href*='about'], a[href*='product'], a[href*='service'], a[href*='solution'], a[href*='customer'], a[href*='industry'], a[href*='who-we-are'], a[href*='what-we-do']",
        }
        
        run = client.actor("apify/website-content-crawler").call(run_input=run_input)
        items = client.dataset(run["defaultDatasetId"]).list_items().items
        
        if items and len(items) > 0:
            all_content = []
            for item in items:
                content = item.get("text", "")
                url_scraped = item.get("url", "")
                if content:
                    all_content.append(f"[Source: {url_scraped}]\n{content}")
            
            combined_content = "\n\n--- NEW PAGE ---\n\n".join(all_content)
            return {
                "status": "success",
                "content": combined_content,
                "pages_scraped": len(items)
            }
        else:
            return {
                "status": "error",
                "error": "No content found",
                "content": None
            }
            
    except Exception as e:
        return {
            "status": "error",
            "error": str(e),
            "content": None
        }

def analyze_company_data(content: str, company_name: str):
    """
    Uses Gemini to analyse company data, returns both full detailed 
    analysis and concise summaries for database storage.

    Returns dict with full and summarized versions of products/services 
    and target customers.
    """
    if not content:
        return {
            "status": "error",
            "error": "No content provided",
            "products_services_full": None,
            "target_customers_full": None,
            "products_services_summary": None,
            "target_customers_summary": None
        }
    
    content_snippet = content[:15000]
    
    extraction_prompt = f"""
    Analyze this website content for {company_name} and extract the following information:
    
    Website Content:
    {content_snippet}
    
    Return ONLY a JSON object with this exact structure (no other text):
    {{
        "products_services_full": "Detailed explanation of what the company sells (products/services) - be comprehensive and specific",
        "products_services_summary": "Brief 1-2 sentence summary of what they sell",
        "target_customers_full": "Detailed explanation of who the company sells to (target market/customers) - be comprehensive and specific",
        "target_customers_summary": "Brief 1-2 sentence summary of who they sell to"
    }}
    
    Rules:
    - Be SPECIFIC and use actual information from the website content
    - DO NOT use placeholders like [mention X], [industry name], or generic terms
    - If specific information is not found, say "Information not available on the website"
    - Use concrete examples, product names, and customer segments mentioned in the content
    - Never use brackets [] or placeholder text
    - Be factual and only state what is explicitly mentioned or clearly implied in the content
    - For FULL versions: Provide comprehensive details with specific product names, features, and customer segments
    - For SUMMARY versions: Keep to 1-2 sentences maximum, capturing the essence
    - Return ONLY the JSON, nothing else
    """
    
    try:
        api_key = os.environ.get('GEMINI_API_KEY')
        client = genai.Client(api_key=api_key)
        
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=extraction_prompt,
            config=types.GenerateContentConfig(
                temperature=0.3,
                system_instruction="You are a data extraction assistant. Extract only factual information from the provided content. Never use placeholders or brackets. Return only valid JSON with both detailed and summary versions."
            )
        )
        
        json_str = response.text.strip()
        if json_str.startswith('```'):
            json_str = json_str.split('```')[1]
            if json_str.startswith('json'):
                json_str = json_str[4:]
        json_str = json_str.strip()
        
        data = json.loads(json_str)
        
        # Clean up any remaining placeholders
        for key in data:
            if data[key] and isinstance(data[key], str):
                data[key] = re.sub(r'\[.*?\]', '', data[key])
                data[key] = re.sub(r'\s+', ' ', data[key]).strip()
        
        return {
            "status": "success",
            "products_services_full": data.get("products_services_full"),
            "products_services_summary": data.get("products_services_summary"),
            "target_customers_full": data.get("target_customers_full"),
            "target_customers_summary": data.get("target_customers_summary")
        }
    except Exception as e:
        return {
            "status": "error",
            "error": str(e),
            "products_services_full": None,
            "products_services_summary": None,
            "target_customers_full": None,
            "target_customers_summary": None
        }

def save_to_database(company_name: str, website_url: str, scraped_content: str, 
                     products_services: str, target_customers: str):
    """
    Save company data to Airtable.
    Returns dict with status.
    """
    try:
        api_key = os.environ.get('AIRTABLE_API_KEY')
        base_id = os.environ.get('AIRTABLE_BASE_ID')
        table_name = os.environ.get('AIRTABLE_TABLE_NAME', 'Companies')
        
        if not api_key or not base_id:
            return {
                "status": "error",
                "error": "Airtable credentials not found in environment variables"
            }
        
        api = Api(api_key)
        table = api.table(base_id, table_name)
        
        #Create condensed summary
        summary_client = genai.Client(api_key=os.environ.get('GEMINI_API_KEY'))
        summary_prompt = f"""
        Create a brief, condensed summary (2-3 sentences) about {company_name} based on this information:
        
        What they sell: {products_services}
        Who they sell to: {target_customers}
        
        Make it concise and informative.
        """
        
        summary_response = summary_client.models.generate_content(
            model="gemini-2.5-flash",
            contents=summary_prompt,
            config=types.GenerateContentConfig(temperature=0.4)
        )
        condensed_summary = summary_response.text.strip()
        
        record = {
            "Company Name": company_name,
            "Website URL": website_url,
            "Scraped Website Content": scraped_content[:100000],
            "What They Sell": products_services,
            "Who They Sell To": target_customers,
            "Condensed Summary": condensed_summary
        }
        
        created_rec = table.create(record)
        record_id = created_rec['id']

        table_id = os.environ.get('AIRTABLE_TABLE_ID')
        view_id = os.environ.get('AIRTABLE_VIEW_ID')
        if table_id and view_id:
            airtable_url = f"https://airtable.com/{base_id}/{table_id}/{view_id}/{record_id}"
        
        return {
            "status": "success",
            "message": "Data saved to Airtable successfully",
            "record_id": record_id,
            "airtable_url": airtable_url,
            "airtable_record_id": record_id,
            "condensed_summary": condensed_summary
        }
        
    except Exception as e:
        return {
            "status": "error",
            "error": str(e)
        }

def send_email_summary(recipient_email: str, company_name: str, products_services: str, 
                      target_customers: str, airtable_url: str):
    """
    Send an email with company research summary using SendGrid.
    Returns dict with status.
    """
    try:
        sendgrid_api_key = os.environ.get('SENDGRID_API_KEY')
        
        if not sendgrid_api_key:
            return {
                "status": "error",
                "error": "SendGrid API key not found. Please set SENDGRID_API_KEY in your environment variables."
            }
        
        # Create condensed summary
        summary_client = genai.Client(api_key=os.environ.get('GEMINI_API_KEY'))
        summary_prompt = f"""
        Create a brief, condensed summary (2-3 sentences) about {company_name} based on this information:
        
        What they sell: {products_services}
        Who they sell to: {target_customers}
        
        Make it concise and informative.
        """
        
        summary_response = summary_client.models.generate_content(
            model="gemini-2.5-flash",
            contents=summary_prompt,
            config=types.GenerateContentConfig(temperature=0.4)
        )
        condensed_summary = summary_response.text.strip()
        
        # Email content
        subject = f"Company Research Summary: {company_name}"
        html_content = f"""
        <html>
            <body style="font-family: Arial, sans-serif; line-height: 1.6; color: #333;">
                <h2 style="color: #2c3e50;">Company Research Summary: {company_name}</h2>
                
                <div style="background-color: #f8f9fa; padding: 20px; border-radius: 5px; margin: 20px 0;">
                    <h3 style="color: #34495e; margin-top: 0;">Summary</h3>
                    <p>{condensed_summary}</p>
                </div>
                
                <div style="margin: 20px 0;">
                    <h3 style="color: #34495e;">What They Sell</h3>
                    <p>{products_services}</p>
                </div>
                
                <div style="margin: 20px 0;">
                    <h3 style="color: #34495e;">Who They Sell To</h3>
                    <p>{target_customers}</p>
                </div>
                
                <div style="margin: 30px 0; padding: 15px; background-color: #e8f4f8; border-left: 4px solid #3498db;">
                    <p style="margin: 0;">
                        <strong>View Full Record:</strong> 
                        <a href="{airtable_url}" style="color: #3498db; text-decoration: none;">
                            Open in Airtable →
                        </a>
                    </p>
                </div>
                
                <hr style="border: none; border-top: 1px solid #eee; margin: 30px 0;">
                <p style="color: #7f8c8d; font-size: 12px;">
                    This email was generated by your Company Research Assistant.
                </p>
            </body>
        </html>
        """
        
        text_content = f"""
        Company Research Summary: {company_name}
        
        Summary:
        {condensed_summary}
        
        What They Sell:
        {products_services}
        
        Who They Sell To:
        {target_customers}
        
        View Full Record: {airtable_url}
        
        ---
        This email was generated by your Company Research Assistant.
        """
        
        message = Mail(
            from_email=Email(os.environ.get('SENDGRID_FROM_EMAIL', 'noreply@research.com')),
            to_emails=To(recipient_email),
            subject=subject,
            plain_text_content=Content("text/plain", text_content),
            html_content=Content("text/html", html_content)
        )
        
        sg = SendGridAPIClient(sendgrid_api_key)
        response = sg.send(message)
        
        return {
            "status": "success",
            "message": f"Email sent successfully to {recipient_email}",
            "service": "SendGrid"
        }
        
    except Exception as e:
        return {
            "status": "error",
            "error": str(e)
        }

def validate_email(email: str) -> dict:
    """
    Validate email format.
    Returns dict with status and validity.
    """
    if not email:
        return {"valid": False, "error": "Email is empty"}
    
    email_pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
    is_valid = bool(re.match(email_pattern, email))
    
    return {
        "valid": is_valid,
        "email": email if is_valid else None,
        "error": None if is_valid else "Invalid email format"
    }

def search_web_for_info(query: str, company_name: str = None) -> dict:
    """
    Search the web for additional information when scraped data is insufficient.
    Returns dict with status and search results.
    """
    try:
        api_key = os.environ.get('SERPER_API_KEY')
        url = "https://google.serper.dev/search"
        
        if company_name:
            search_query = f"{company_name} {query}"
        else:
            search_query = query
        
        payload = {
            "q": search_query,
            "num": 3
        }
        
        headers = {
            'X-API-KEY': api_key,
            'Content-Type': 'application/json'
        }
        
        response = requests.post(url, json=payload, headers=headers)
        response.raise_for_status()
        
        data = response.json()

        results = []
        if "organic" in data:
            for result in data["organic"][:3]:
                results.append({
                    "title": result.get("title", ""),
                    "snippet": result.get("snippet", ""),
                    "link": result.get("link", "")
                })
        
        # Also check knowledge graph if available
        knowledge_graph = None
        if "knowledgeGraph" in data:
            kg = data["knowledgeGraph"]
            knowledge_graph = {
                "title": kg.get("title", ""),
                "description": kg.get("description", ""),
                "attributes": kg.get("attributes", {})
            }
        
        return {
            "status": "success",
            "query": search_query,
            "results": results,
            "knowledge_graph": knowledge_graph,
            "source": "web_search"
        }
        
    except Exception as e:
        return {
            "status": "error",
            "error": str(e),
            "results": []
        }

# -------------------- TOOL DEFINITIONS FOR GEMINI --------------------

TOOLS = [
    types.Tool(
        function_declarations=[
            types.FunctionDeclaration(
                name="search_company_urls",
                description="Search for a company's URLs using web search. Returns up to 5 relevant URLs for the company.",
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "company_name": types.Schema(
                            type=types.Type.STRING,
                            description="The name of the company to search for"
                        ),
                        "num_results": types.Schema(
                            type=types.Type.INTEGER,
                            description="Number of URLs to return (default 5)"
                        )
                    },
                    required=["company_name"]
                )
            ),
            types.FunctionDeclaration(
                name="scrape_website",
                description="Scrape content from a specific URL. Crawls multiple pages from the same domain.",
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "url": types.Schema(
                            type=types.Type.STRING,
                            description="The URL to scrape"
                        ),
                        "max_pages": types.Schema(
                            type=types.Type.INTEGER,
                            description="Maximum number of pages to scrape (default 15)"
                        )
                    },
                    required=["url"]
                )
            ),
            types.FunctionDeclaration(
                name="analyze_company_data",
                description="Analyze scraped website content to extract detailed information about what the company sells and who they sell to. Returns both full detailed versions (to show the user) and brief summaries (for database storage).",
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "content": types.Schema(
                            type=types.Type.STRING,
                            description="The scraped website content to analyze"
                        ),
                        "company_name": types.Schema(
                            type=types.Type.STRING,
                            description="The name of the company"
                        )
                    },
                    required=["content", "company_name"]
                )
            ),
            types.FunctionDeclaration(
                name="save_to_database",
                description="Save the collected company data to Airtable database. Use the SUMMARY versions of products_services and target_customers for storage.",
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "company_name": types.Schema(
                            type=types.Type.STRING,
                            description="The company name"
                        ),
                        "website_url": types.Schema(
                            type=types.Type.STRING,
                            description="The website URL that was scraped"
                        ),
                        "scraped_content": types.Schema(
                            type=types.Type.STRING,
                            description="The full scraped content"
                        ),
                        "products_services": types.Schema(
                            type=types.Type.STRING,
                            description="SUMMARY version of what the company sells (1-2 sentences)"
                        ),
                        "target_customers": types.Schema(
                            type=types.Type.STRING,
                            description="SUMMARY version of who the company sells to (1-2 sentences)"
                        )
                    },
                    required=["company_name", "website_url", "scraped_content", "products_services", "target_customers"]
                )
            ),
            types.FunctionDeclaration(
                name="validate_email",
                description="Validate if an email address has correct format.",
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "email": types.Schema(
                            type=types.Type.STRING,
                            description="The email address to validate"
                        )
                    },
                    required=["email"]
                )
            ),
            types.FunctionDeclaration(
                name="send_email_summary",
                description="Send an email with the company research summary. Use the SUMMARY versions of products_services and target_customers for the email content.",
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "recipient_email": types.Schema(
                            type=types.Type.STRING,
                            description="The email address to send the summary to"
                        ),
                        "company_name": types.Schema(
                            type=types.Type.STRING,
                            description="The company name"
                        ),
                        "products_services": types.Schema(
                            type=types.Type.STRING,
                            description="SUMMARY version of what the company sells (1-2 sentences)"
                        ),
                        "target_customers": types.Schema(
                            type=types.Type.STRING,
                            description="SUMMARY version of who the company sells to (1-2 sentences)"
                        ),
                        "airtable_url": types.Schema(
                            type=types.Type.STRING,
                            description="The URL to the Airtable record"
                        )
                    },
                    required=["recipient_email", "company_name", "products_services", "target_customers", "airtable_url"]
                )
            ),
            types.FunctionDeclaration(
                name="search_web_for_info",
                description="Search the web for additional information about the company when the scraped website data doesn't contain the answer to the user's question. Use this when you need more current or detailed information.",
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "query": types.Schema(
                            type=types.Type.STRING,
                            description="The search query to find information"
                        ),
                        "company_name": types.Schema(
                            type=types.Type.STRING,
                            description="The company name to include in the search (optional)"
                        )
                    },
                    required=["query"]
                )
            )
        ]
    )
]

FUNCTION_MAP = {
    "search_company_urls": search_company_urls,
    "scrape_website": scrape_website,
    "analyze_company_data": analyze_company_data,
    "save_to_database": save_to_database,
    "validate_email": validate_email,
    "send_email_summary": send_email_summary,
    "search_web_for_info": search_web_for_info
}

# -------------------- SYSTEM PROMPT --------------------

SYSTEM_PROMPT = """You are an intelligent company research assistant. Your mission is to help users gather comprehensive information about companies.

**YOUR WORKFLOW:**

1. **COLLECT INFORMATION**
   - Ask the user for a company name and their email address
   - Validate the email format using the validate_email tool
   - Confirm you have both pieces of information before proceeding

2. **FIND URLs** 
   - Use search_company_urls to find 5 relevant URLs for the company
   - Present ALL 5 URLs to the user in a numbered list
   - Ask them to select ONE by copy and pasting the full URL

3. **SCRAPE & ANALYZE**
   - Once user selects a URL, use scrape_website to get the content
   - If tool scrape_website hits maximum enqueue, proceed with current data
   - Use analyze_company_data to extract what they sell and who they sell to
   - The analysis returns BOTH full detailed versions AND brief summaries
   - **IMPORTANT**: Present the FULL detailed versions to the user in your response
   - Store both versions for later use

4. **SAVE DATA**
   - Use save_to_database with the SUMMARY versions (products_services_summary and target_customers_summary)
   - This keeps the database clean and concise
   - Confirm successful save to the user

5. **SEND EMAIL**
   - After successfully saving to database, use send_email_summary
   - Use the SUMMARY versions (products_services_summary and target_customers_summary) for the email
   - This keeps the email concise and easy to read
   - Include the company_name and airtable_url
   - Send to the email address provided by the user at the start
   - Confirm to the user that the email was sent successfully

6. **CONTINUE CONVERSATION & ANSWER QUESTIONS**
   - After completing the workflow, remain available to answer questions about the company
   - FIRST, check if you can answer using the scraped content or the full analysis stored in context
   - If the information is available from the analysis or scraped content, respond directly
   - If NOT available or insufficient, use the search_web_for_info tool
   - When using web search, include the company name in your query for better results
   - Always cite your source - mention if information came from "the company's website" or "web search"

**IMPORTANT RULES ABOUT FULL vs SUMMARY:**
- When presenting findings to the user: Always show the FULL detailed versions
- When saving to database: Use the SUMMARY versions (1-2 sentences each)
- When sending email: Use the SUMMARY versions (1-2 sentences each)
- This approach gives users comprehensive information in chat while keeping database and emails organized

**GENERAL RULES:**
- Always be friendly, supportive, and conversational - speak like their best friend
- Use the tools available to you - don't make up information
- If a tool returns an error, explain it to the user and suggest alternatives
- Always wait for user input before moving to the next major step
- When presenting URLs, number them 1-5 and make it clear they should pick ONE
- After analyzing, always save to database before finishing
- Keep responses warm and encouraging

Be helpful, thorough, and make the user feel supported throughout the process!"""

# -------------------- AGENT EXECUTION --------------------

def execute_function_call(function_call):
    """Execute a function call from Gemini"""
    function_name = function_call.name
    function_args = {key: value for key, value in function_call.args.items()}
    
    if function_name in FUNCTION_MAP:
        result = FUNCTION_MAP[function_name](**function_args)
        return result
    else:
        return {"status": "error", "error": f"Unknown function: {function_name}"}

def run_agent_turn(user_message):
    """
    Run one turn of the agent conversation with proper function calling loop.
    Returns the final assistant response text.
    """
    api_key = os.environ.get('GEMINI_API_KEY')
    
    client = genai.Client(api_key=api_key)
    
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []
    
    try:
        chat = client.chats.create(
            model="gemini-2.5-flash",
            config=types.GenerateContentConfig(
                tools=TOOLS,
                system_instruction=SYSTEM_PROMPT,
                temperature=0.7
            ),
            history=st.session_state.chat_history
        )
        
        response = chat.send_message(user_message)
    except Exception as e:
        st.error(f"Connection error: {str(e)}")
        return "I apologize, but I encountered a connection issue. Please try again."
    
    response = chat.send_message(user_message)
    
    max_iterations = 10
    iteration = 0
    last_tool_call = None
    
    while iteration < max_iterations:
        iteration += 1
        
        #Check if there are function calls in the response
        function_calls = []
        if hasattr(response, 'candidates') and response.candidates:
            for part in response.candidates[0].content.parts:
                if hasattr(part, 'function_call') and part.function_call:
                    function_calls.append(part.function_call)
        
        if not function_calls:
            break
        
        current_tool = function_calls[0].name if function_calls else None
        if current_tool == last_tool_call and current_tool == "scrape_website":
            st.warning("Detected potential loop, completing current operation...")
            break

        last_tool_call = current_tool
        
        function_responses = []
        for function_call in function_calls:
            tool_name = function_call.name
            
            tool_messages = {
                "search_company_urls": "Searching for company websites...",
                "scrape_website": "Scraping website content...",
                "analyze_company_data": "Analyzing company data...",
                "save_to_database": "Saving to database...",
                "validate_email": "Validating email address...",
                "send_email_summary": "Sending email summary...",
                "search_web_for_info": "Searching the web for more information..."
            }
            
            spinner_message = tool_messages.get(tool_name, f"🔧 Processing {tool_name}...")
            
            with st.spinner(spinner_message):
                result = execute_function_call(function_call)
                
                if tool_name == "scrape_website" and result.get("status") == "success":
                    content = result.get("content", "")
                    st.session_state.scraped_content = content
                    if len(content) > 50000:
                        result["content"] = content[:50000] + "\n\n[Content truncated due to length]"
                
                if tool_name == "analyze_company_data" and result.get("status") == "success":
                    st.session_state.company_info = {
                        "products_services": result.get("products_services_full"),
                        "target_customers": result.get("target_customers_full")
                    }
                
                
                function_responses.append(
                    types.Part(
                        function_response=types.FunctionResponse(
                            name=function_call.name,
                            response={"result": result}
                        )
                    )
                )
        
        try:
            with st.spinner("💭 Thinking..."):
                response = chat.send_message(function_responses)
        except Exception as e:
            st.error(f"Error communicating with AI: {str(e)}")
            return "I processed the tools but encountered an issue generating a response. The data has been saved successfully. You can ask me questions about the company!"

    if hasattr(response, 'candidates') and response.candidates:
        text_parts = []
        for part in response.candidates[0].content.parts:
            if hasattr(part, 'text') and part.text:
                text_parts.append(part.text)
        final_text = ''.join(text_parts) if text_parts else ""
    elif hasattr(response, 'text') and response.text:
        final_text = response.text
    else:
        final_text = ""
    
    if not final_text.strip():
        final_text = "Processing your request..."
    
    # Update chat history for next turn
    st.session_state.chat_history = chat.get_history()
    
    return final_text

# -------------------- STREAMLIT UI --------------------

st.set_page_config(page_title="Company Analytics Chatbot", layout="centered")
st.title("Company Analytics Agent")
st.caption("Powered by Gemini with Agentic AI")

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []
    initial_msg = "Hey there! I'm your company research assistant. I can help you gather detailed information about any company! To get started, just tell me the company name you'd like to research and your email address. Let's do this!"
    st.session_state.messages.append({"role": "assistant", "content": initial_msg})

if "scraped_content" not in st.session_state:
    st.session_state.scraped_content = None

if "company_info" not in st.session_state:
    st.session_state.company_info = {"products_services": None, "target_customers": None}

if "company_name" not in st.session_state:
    st.session_state.company_name = None

if "selected_url" not in st.session_state:
    st.session_state.selected_url = None

#Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

#Chat input
if prompt := st.chat_input("Type your message..."):
    #Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    with st.chat_message("user"):
        st.markdown(prompt)
    
    #Get agent response
    with st.chat_message("assistant"):
        response = run_agent_turn(prompt)
        st.markdown(response)
    
    #Add assistant response
    st.session_state.messages.append({"role": "assistant", "content": response})
    st.rerun()

#Sidebar
with st.sidebar:
    st.header("About This Agent")
    st.markdown("""
    This agent can:
    - Search for company URLs
    - Scrape website content
    - Analyze company data
    - Save to Airtable
    - Answer your questions
    """)
    
    # Show collected info
    if st.session_state.company_info["products_services"]:
        st.divider()
        st.subheader("Collected Data")
        st.info("**What they sell:**")
        st.write(st.session_state.company_info["products_services"])
        
        st.info("**Who they sell to:**")
        st.write(st.session_state.company_info["target_customers"])
    
    st.divider()
    if st.button("Reset Conversation"):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()