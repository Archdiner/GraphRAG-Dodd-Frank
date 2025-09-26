import os
import pandas as pd
import tiktoken
import asyncio
import nest_asyncio
import typing
from rich import print
from graphrag.query.indexer_adapters import read_indexer_entities, read_indexer_reports
from graphrag.query.llm.oai.chat_openai import ChatOpenAI
from graphrag.query.llm.oai.typing import OpenaiApiType
from graphrag.query.structured_search.global_search.community_context import GlobalCommunityContext
from graphrag.query.structured_search.global_search.search import GlobalSearch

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
INPUT_DIR = os.getenv("GRAPHRAG_OUTPUT_DIR", "./output/20240721-094231/artifacts")  #replace with your path to artifacts folder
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
# Define the async main function
async def get_response(query: str):
    result = await search_engine.asearch(query)
    return result

#Define query and call search function
query = "What is the Dodd Frank Act?"
result = asyncio.run(get_response(query))

# print output
print(result.response)
# inspect number of LLM calls and tokens
print(f"LLM calls: {result.llm_calls}. LLM tokens: {result.prompt_tokens}")