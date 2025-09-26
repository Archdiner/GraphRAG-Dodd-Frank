import os
import re
import pandas as pd
import tiktoken
import asyncio
import nest_asyncio
import pdfplumber
import typing
import streamlit as st
import fitz  # PyMuPDF
from io import BytesIO
from rich import print
from graphrag.query.indexer_adapters import read_indexer_entities, read_indexer_reports
from graphrag.query.llm.oai.chat_openai import ChatOpenAI
from graphrag.query.llm.oai.typing import OpenaiApiType
from graphrag.query.structured_search.global_search.community_context import GlobalCommunityContext
from graphrag.query.structured_search.global_search.search import GlobalSearch
from graphrag.query.indexer_adapters import (
    read_indexer_entities,
    read_indexer_relationships,
    read_indexer_reports,
    read_indexer_text_units,
)

# Initialize asyncio and nest_asyncio to allow running async functions within Streamlit
nest_asyncio.apply()

# Set up the OpenAI API
api_key = os.environ["GRAPHRAG_API_KEY"]
llm_model = "gpt-4o"

llm = ChatOpenAI(
    api_key=api_key,
    api_base=os.getenv('GRAPHRAG_API_BASE', 'https://cae-riig-estate-tech-openai.openai.azure.com/'),
    deployment_name=os.getenv('GRAPHRAG_DEPLOYMENT_NAME', 'gpt-4o_model'),
    api_version=os.getenv('GRAPHRAG_API_VERSION', '2024-02-15-preview'),
    model=llm_model,
    api_type=OpenaiApiType.AzureOpenAI,
    max_retries=20,
)

token_encoder = tiktoken.get_encoding("cl100k_base")

# Parquet files generated from indexing pipeline
INPUT_DIR = os.getenv("GRAPHRAG_OUTPUT_DIR", "C:/Users/aariz/graphrag_experimentation/output/20240721-094231/artifacts") #replace with your path to artifacts folder
COMMUNITY_REPORT_TABLE = "create_final_community_reports"
ENTITY_TABLE = "create_final_nodes"
ENTITY_EMBEDDING_TABLE = "create_final_entities"

# Community level in the Leiden community hierarchy from which we will load the community reports
COMMUNITY_LEVEL = 2
entity_df = pd.read_parquet(f"{INPUT_DIR}/{ENTITY_TABLE}.parquet")
report_df = pd.read_parquet(f"{INPUT_DIR}/{COMMUNITY_REPORT_TABLE}.parquet")
entity_embedding_df = pd.read_parquet(f"{INPUT_DIR}/{ENTITY_EMBEDDING_TABLE}.parquet")

reports = read_indexer_reports(report_df, entity_df, COMMUNITY_LEVEL)
entities = read_indexer_entities(entity_df, entity_embedding_df, COMMUNITY_LEVEL)
print(f"Report records: {len(report_df)}")
report_df.head()

context_builder = GlobalCommunityContext(
    community_reports=reports,
    entities=entities,  # default to None if you don't want to use community weights for ranking
    token_encoder=token_encoder,
)

# Setup Global Search
context_builder_params = {
    "use_community_summary": False,
    "shuffle_data": True,
    "include_community_rank": True,
    "min_community_rank": 0,
    "community_rank_name": "rank",
    "include_community_weight": True,
    "community_weight_name": "occurrence weight",
    "normalize_community_weight": True,
    "max_tokens": 35000,
    "context_name": "Reports",
}
map_llm_params = {"max_tokens": 4000, "temperature": 0.0}
reduce_llm_params = {"max_tokens": 3000, "temperature": 0.0}

search_engine = GlobalSearch(
    llm=llm,
    context_builder=context_builder,
    token_encoder=token_encoder,
    max_data_tokens=110000,
    map_llm_params=map_llm_params,
    reduce_llm_params=reduce_llm_params,
    allow_general_knowledge=False,
    json_mode=False,
    context_builder_params=context_builder_params,
    concurrent_coroutines=10,
    response_type="multiple-page report",
)

st.set_page_config(
    page_title="Ask Dodd Frank",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="collapsed",
)
st.title="Ask Dodd Frank"

# Initialize session state for selected report
if "selected_report" not in st.session_state:
    st.session_state.selected_report = None

# Define the async main function
async def main(query: str):
    result = await search_engine.asearch(query)
    return result

def extract_report_ids(text):
    # Regular expression to find all report IDs in the format [Data: Reports (ID1, ID2, ...)]
    pattern = re.compile(r'\[Data: Reports \((.*?)\)\]')
    matches = pattern.findall(text)

    # Extract and flatten the list of IDs
    report_ids = []
    for match in matches:
        ids = match.split(', ')
        report_ids.extend(ids)
    
    # Filter out non-integer values
    report_ids = [id for id in report_ids if id.isdigit()]
    
    # Convert IDs to integers
    report_ids = [int(id) for id in report_ids]
    
    return report_ids

def generate_report_link(report_id):
    # Create a clickable markdown link for the report
    link = f"[{report_id}](#)"
    return link

def extract_all_pages_as_images(file_path):
    """
    Extract all pages from a PDF file as images.

    Args:
        file_upload (st.UploadedFile): Streamlit file upload object containing the PDF.

    Returns:
        List[Any]: A list of image objects representing each page of the PDF.
    """
    pdf_pages = []
    with pdfplumber.open(file_path) as pdf:
        pdf_pages = [page.to_image().original for page in pdf.pages]
    return pdf_pages


# Layout with columns
col1, col2 = st.columns([2, 1.5])

pdf_path = "streamlit_input/DODD_FRANK.pdf" 
pdf_pages = extract_all_pages_as_images(pdf_path)
st.session_state["pdf_pages"] = pdf_pages

query = col1.chat_input("Enter your query:")

# Chatbot in the left column
with col1:
    with st.container(height=700, border=True):

        st.subheader("Dodd Frank Insights")
        # Initialize session state for chat history
        if "messages" not in st.session_state:
            st.session_state.messages = []

        # Display chat messages
        for message in st.session_state.messages:
            avatar = "🤖" if message["role"] == "assistant" else "😎"
            with st.chat_message(message["role"], avatar=avatar):
                st.markdown(message["content"])

        # User input for new messages
        query = query

        if query:
            st.session_state.messages.append({"role": "user", "content": query})
            with st.chat_message("user", avatar="😎"):
                st.markdown(query)

            # Asynchronously get the response
            async def get_response(query):
                result = await main(query)
                print(result.response)
                return result.response  # Adjusted to access the correct attribute

            # Use an async function to handle the response
            async def handle_query(query):
                response = await get_response(query)

                # Extract report IDs from the response and generate links
                report_ids = extract_report_ids(response)
                links = "\n".join([generate_report_link(rid) for rid in report_ids])
                response_with_links = f"{response}\n\nSources:\n{links}"

                st.session_state.messages.append({"role": "assistant", "content": response_with_links})
                with st.chat_message("assistant", avatar="🤖"):
                    st.markdown(response_with_links)

            # Run the async function in the Streamlit app context
            asyncio.run(handle_query(query))


# Add JavaScript to handle link clicks
link_click_script = """
<script>
    const links = [...document.querySelectorAll('a')];
    links.forEach(link => {
        link.addEventListener('click', (e) => {
            const reportId = e.target.innerText.match(/Report (\d+)/)[1];
            if (reportId) {
                fetch('/?link_clicked=' + reportId);
            }
        });
    });
</script>
"""
st.markdown(link_click_script, unsafe_allow_html=True)

query_params = st.query_params
# Handle link click event from query params
if "link_clicked" in query_params:
    report_id = query_params["link_clicked"]
    st.session_state["link_clicked"] = report_id


with col2:
    with st.container(height=700, border=True):
        tabs = st.tabs(["Original Text", "Report Content"])
        with tabs[0]:
            st.subheader("Dodd Frank Full Text")
            for page_image in pdf_pages:
                st.image(page_image)

        with tabs[1]:
            st.subheader("Report Content")
            if st.session_state.selected_report is not None:
                report_id = st.session_state.selected_report
                report = next((r for r in reports if r.id == str(report_id)), None)
                if report:
                    st.markdown(report.full_content)
                else:
                    st.write(f"No report found with ID: {report_id}")
            else:
                st.write("Select a report to view its content.")

    
        



