import os
import re
import pandas as pd
import tiktoken
import asyncio
import nest_asyncio
import chainlit as cl
from rich import print
from graphrag.query.indexer_adapters import read_indexer_entities, read_indexer_reports
from graphrag.query.llm.oai.chat_openai import ChatOpenAI
from graphrag.query.llm.oai.typing import OpenaiApiType
from graphrag.query.structured_search.global_search.community_context import GlobalCommunityContext
from graphrag.query.structured_search.global_search.search import GlobalSearch

api_key = os.environ["GRAPHRAG_API_KEY"]
llm_model = "gpt-4o"

llm = ChatOpenAI(
    api_key=api_key,
    api_base=os.getenv('GRAPHRAG_API_BASE', 'https://cae-riig-estate-tech-openai.openai.azure.com/'),
    deployment_name=os.getenv('GRAPHRAG_DEPLOYMENT_NAME', 'gpt-4o_model'),
    api_version=os.getenv('GRAPHRAG_API_VERSION', '2024-02-15-preview'),
    model=llm_model,
    api_type=OpenaiApiType.AzureOpenAI,  # OpenaiApiType.OpenAI or OpenaiApiType.AzureOpenAI
    max_retries=20,
)

token_encoder = tiktoken.get_encoding("cl100k_base")

# parquet files generated from indexing pipeline
INPUT_DIR = os.getenv("GRAPHRAG_OUTPUT_DIR", "C:/Users/aariz/graphrag_experimentation/output/20240721-094231/artifacts") #replace with your path to artifacts folder
COMMUNITY_REPORT_TABLE = "create_final_community_reports"
ENTITY_TABLE = "create_final_nodes"
ENTITY_EMBEDDING_TABLE = "create_final_entities"

# community level in the Leiden community hierarchy from which we will load the community reports
# higher value means we use reports from more fine-grained communities (at the cost of higher computation cost)

COMMUNITY_LEVEL = 2
entity_df = pd.read_parquet(f"{INPUT_DIR}/{ENTITY_TABLE}.parquet")
report_df = pd.read_parquet(f"{INPUT_DIR}/{COMMUNITY_REPORT_TABLE}.parquet")
entity_embedding_df = pd.read_parquet(f"{INPUT_DIR}/{ENTITY_EMBEDDING_TABLE}.parquet")

reports = read_indexer_reports(report_df, entity_df, COMMUNITY_LEVEL)
entities = read_indexer_entities(entity_df, entity_embedding_df, COMMUNITY_LEVEL)
print(f"Report records: {len(report_df)}")
# Print out the first item in the list to understand its structure
print(reports[0].full_content)
report_df.head()

context_builder = GlobalCommunityContext(
    community_reports=reports,
    entities=entities,  # default to None if you don't want to use community weights for ranking
    token_encoder=token_encoder,
)

# 3. Setup Global Search
context_builder_params = {
    "use_community_summary": False,
    "shuffle_data": True, 
    "include_community_rank": True, 
    "min_community_rank": 0, 
    "community_rank_name": "rank", 
    "include_community_weight": True, 
    "community_weight_name": "occurrence weight", 
    "normalize_community_weight": True, 
    "max_tokens": 35000, #max tokens for use in building context. Higher = more context, less room for prompt
    "context_name": "Reports", 
    }
map_llm_params = { "max_tokens": 4000, "temperature": 0.0, } #tokens per response obtained during this stage
reduce_llm_params = { "max_tokens": 3000, "temperature": 0.0, }

search_engine = GlobalSearch(
    llm=llm,
    context_builder=context_builder,
    token_encoder=token_encoder,
    max_data_tokens=110000, #data input
    map_llm_params=map_llm_params,
    reduce_llm_params=reduce_llm_params,
    allow_general_knowledge=False, #set to true if want GK, may increase hallucinations
    json_mode=False, #true if model supports this
    context_builder_params=context_builder_params,
    concurrent_coroutines=10,
    response_type="between 1 and 3 paragraphs", # Free form text explaining output format e.g. prioritized list, single paragraph etc.
)

reports = None

def initialize_reports():
    global reports
    # Setting up reports as a global variable. Accessible everywhere.
    report_df = pd.read_parquet(f"{INPUT_DIR}/{COMMUNITY_REPORT_TABLE}.parquet")
    entity_df = pd.read_parquet(f"{INPUT_DIR}/{ENTITY_TABLE}.parquet")
    entity_embedding_df = pd.read_parquet(f"{INPUT_DIR}/{ENTITY_EMBEDDING_TABLE}.parquet")
    COMMUNITY_LEVEL = 2
    reports = read_indexer_reports(report_df, entity_df, COMMUNITY_LEVEL)

initialize_reports()  #Initialize the reports at the start

#Setup async def main function
async def main(query: str):
    result = await search_engine.asearch(query)
    return result

def extract_report_ids(text):
    pattern = r'\[Data: Reports \((.*?)\)\]' #pattern of each data reports as defined in 
    matches = re.findall(pattern, text)
    report_ids = []
    for match in matches:
        ids = match.split(', ')
        for id in ids:
            if id.isdigit():
                report_ids.append(int(id))
    return report_ids

def replace_report_ids_with_links(text, report_ids, text_elements):
    for report_id in report_ids:
        report_name = f"{report_id}"
        for r in reports:
            if str(r.id) == str(report_id):
                report = r
                break

        # Create the text element referenced in the message
        text_elements.append(
            cl.Text(content=report.full_content, name=report_name, display="side")
        )
        
        # Replace report ID in text with the corresponding source name
        text = text.replace(str(report_id), report_name)
    
    return text


@cl.on_message
async def handle_message(message: cl.Message):
    global reports
    query = message.content
    result = await main(query)
    response = result.response

    # Extract report IDs and replace them with clickable links
    report_ids = extract_report_ids(response)
    
    text_elements = []

    # Replace report IDs in response with source names and collect text elements
    response_with_links = replace_report_ids_with_links(response, report_ids, text_elements)

    await cl.Message(content=response_with_links, elements=text_elements).send()


@cl.on_chat_start
async def on_chat_start():
    # Display a greeting message with a title
    await cl.Message(content="# Dodd-Frank Act Information\nWelcome to the Dodd-Frank Act Information Chatbot! You can ask questions about the Dodd-Frank Act and view the full text of the act.").send()
    
    # Sending the Dodd-Frank PDF with the local file path
    elements = [
        cl.Pdf(name="Dodd-Frank Act", display="side", path="./app_ui_input/DODD_FRANK.pdf")
    ]
    await cl.Message(content="Here is the Dodd-Frank Act PDF:", elements=elements).send()


# Entry point for running the application
if __name__ == "__main__":
    reports = read_indexer_reports(report_df, entity_df, COMMUNITY_LEVEL)
    cl.run()

