import pandas as pd
import numpy as np
import pandas_gbq
from datetime import datetime, timedelta
from textwrap import dedent
from agno.agent import Agent
from agno.tools.reasoning import ReasoningTools
from agno.models.google import Gemini
import os
import logging
# import functions_framework
import json
# from google.cloud import bigquery
import json
from google.cloud import bigquery
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
import time
from dotenv import load_dotenv
import sys
# Load environment variables from .env file
load_dotenv()

# --- ENV VARS ---
GEMINI_MODEL_ID = os.getenv("GEMINI_MODEL_ID", "gemini-2.5-flash")
GEMINI_PROJECT_ID = os.getenv("GEMINI_PROJECT_ID", "i2o-dev-resources")
GEMINI_LOCATION = os.getenv("GEMINI_LOCATION", "us-central1")
GEMINI_COST_OUTPUT = float(os.getenv("GEMINI_COST_OUTPUT", "0.000025"))
GEMINI_COST_INPUT = float(os.getenv("GEMINI_COST_INPUT", "0.0000003"))
PROMPT_DIR = os.getenv("PROMPT_DIR", "prompts/")

# --- LOGGING SETUP ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s %(levelname)s %(message)s',
    handlers=[
        logging.StreamHandler()
    ]
)

# Log ENV variables
logging.info(f"GEMINI_MODEL_ID: {GEMINI_MODEL_ID}")
logging.info(f"GEMINI_PROJECT_ID: {GEMINI_PROJECT_ID}")
logging.info(f"GEMINI_LOCATION: {GEMINI_LOCATION}")
logging.info(f"GEMINI_COST_OUTPUT: {GEMINI_COST_OUTPUT}")
logging.info(f"GEMINI_COST_INPUT: {GEMINI_COST_INPUT}")
logging.info(f"PROMPT_DIR: {PROMPT_DIR}")

# --- UTILS ---
def get_bq_df(sql, project_id):
    try:
        logging.info(f"Running Query (start): {sql[:100]}...")
        df = pandas_gbq.read_gbq(sql, project_id=project_id)
        logging.info(f"Reading Successful: {len(df)} rows fetched.")
    except Exception as e:
        logging.error('Reading data NOT successful ' + str(e) + str(e.__traceback__.tb_lineno))
        exit(1)
    return df


def load_prompt(path):
    try:
        with open(path, 'r', encoding='utf-8') as f:
            prompt = f.read()
        logging.info(f"Loaded prompt from {path}")
        return prompt
    except Exception as e:
        logging.error(f"Failed to load prompt from {path}: {e}")
        raise


def get_org_type(project_id):
    orgtype_query = """
        SELECT DISTINCT(org_type)
        FROM CC_I2O_DATA_MART.viz_product_metrics
        WHERE org_type LIKE 'Amazon%'
        ORDER BY org_type desc
    """
    orgtype_df = get_bq_df(orgtype_query, project_id)
    orgtype_list = orgtype_df['org_type'].to_list()
    if len(orgtype_list) == 1:
        return orgtype_list[0]
    elif len(orgtype_list) > 1:
        # Prefer Amazon_1PP if both present
        for org in orgtype_list:
            if org == "Amazon_1PP":
                return org
        return orgtype_list[0]  # fallback
    else:
        raise ValueError("No org_type found for project_id: " + project_id)


def get_brand(project_id):
    # Map your project_id to brand here - further needs to be updated to read from some query
    project_brand_map = {
        "i2o-preprod-dermae": "DERMA E",
        "i2o-preprod-zep": "Zep Inc.",
        'i2o-qa-sv1': 'DERMA E'
    }
    return project_brand_map.get(project_id, "Amazon.com")


# def write_llm_insights_to_bq(df_summarizer_results, ORG_TYPE, REGION, END_DATE, project_id, MARKETPLACE):
#     # Add metadata columns
#     df_summarizer_results['org_type'] = ORG_TYPE
#     df_summarizer_results['marketplace'] = MARKETPLACE
#     df_summarizer_results['region'] = REGION
#     df_summarizer_results['period'] = END_DATE
#     df_summarizer_results['load_id'] = datetime.now(timezone.utc)
#     df_summarizer_results['module_name'] = 'Pricing LLM Insights Summary'
#     df_summarizer_results['reporting_range'] = 'Daily'
#     df_summarizer_results['insight_group'] = 'product_code'
#     df_summarizer_results['group_value'] = df_summarizer_results['product_id']
#     df_summarizer_results['group_rank'] = df_summarizer_results.groupby('product_id').cumcount() + 1
#
#     # Format insights as JSON string
#     df_summarizer_results['insights'] = df_summarizer_results.apply(
#         lambda row: json.dumps({"Header": row['header'], "Insight": row['insight']}, ensure_ascii=False),
#         axis=1
#     )
#
#     final_cols = [
#         'org_type', 'marketplace', 'region', 'period', 'load_id', 'module_name',
#         'reporting_range', 'insight_group', 'group_value', 'group_rank', 'insights'
#     ]
#
#     # Check if token columns exist, if not add them with default values
#     for col in ['input_tokens', 'output_tokens', 'total_tokens', 'cost', 'run_status']:
#         if col not in df_summarizer_results.columns:
#             df_summarizer_results[col] = 0 if col != 'run_status' else 'Failed'
#
#     df_bq = df_summarizer_results[final_cols]
#
#     client = bigquery.Client(project=project_id)
#     main_table_id = f'{project_id}.CC_I2O_DATA_MART.viz_llm_insights'
#
#     product_ids = df_bq['group_value'].unique().tolist()
#     if not product_ids:
#         logging.warning("No data to write to BigQuery.")
#         return
#
#     logging.info(f"Writing {len(df_bq)} rows to BigQuery for {len(product_ids)} products")
#
#     product_ids_str = ','.join([f"'{pid}'" for pid in product_ids])
#     delete_sql = f"""
#     DELETE FROM `{main_table_id}`
#     WHERE period = '{END_DATE}'
#     AND group_value IN ({product_ids_str})
#     AND module_name = 'Pricing LLM Insights Summary'
#     AND org_type = '{ORG_TYPE}'
#     AND marketplace = '{MARKETPLACE}'
#     AND region = '{REGION}'
#     """
#     client.query(delete_sql).result()
#     logging.info(f"Deleted existing data for period {END_DATE}")
#
#     job = client.load_table_from_dataframe(
#         df_bq, main_table_id,
#         job_config=bigquery.LoadJobConfig(write_disposition="WRITE_APPEND")
#     )
#     job.result()
#     logging.info(f"BigQuery write successful: {len(df_bq)} rows inserted")

def write_llm_insights_to_bq(df_summarizer_results, ORG_TYPE, REGION, END_DATE, project_id, MARKETPLACE):
    # Add metadata columns
    df_summarizer_results['org_type'] = ORG_TYPE
    df_summarizer_results['marketplace'] = MARKETPLACE
    df_summarizer_results['region'] = REGION
    df_summarizer_results['period'] = END_DATE
    df_summarizer_results['load_id'] = datetime.now(timezone.utc)
    df_summarizer_results['module_name'] = 'Pricing LLM Insights Summary'
    df_summarizer_results['reporting_range'] = 'Daily'
    df_summarizer_results['insight_group'] = 'Product_code'
    df_summarizer_results['group_value'] = df_summarizer_results['product_id']
    df_summarizer_results['group_rank'] = df_summarizer_results.groupby('product_id').cumcount() + 1

    # Format insights as JSON string
    df_summarizer_results['insights'] = df_summarizer_results.apply(
        lambda row: json.dumps({"Header": row['header'], "Insight": row['insight']}, ensure_ascii=False),
        axis=1
    )

    final_cols = [
        'org_type', 'marketplace', 'region', 'period', 'load_id', 'module_name',
        'reporting_range', 'insight_group', 'group_value', 'group_rank', 'insights'
    ]

    df_bq = df_summarizer_results[final_cols]

    client = bigquery.Client(project=project_id)
    main_table_id = f'{project_id}.CC_I2O_DATA_MART.viz_llm_insights'

    product_ids = df_bq['group_value'].unique().tolist()
    if not product_ids:
        logging.warning("No data to write to BigQuery.")
        return

    logging.info(f"Writing {len(df_bq)} rows to BigQuery for {len(product_ids)} products")

    product_ids_str = ','.join([f"'{pid}'" for pid in product_ids])
    delete_sql = f"""
    DELETE FROM `{main_table_id}`
    WHERE period = '{END_DATE}' 
    AND group_value IN ({product_ids_str})
    AND module_name = 'Pricing LLM Insights Summary'
    AND org_type = '{ORG_TYPE}'
    AND marketplace = '{MARKETPLACE}'
    AND region = '{REGION}'
    """
    client.query(delete_sql).result()
    logging.info(f"Deleted existing data for period {END_DATE}")

    job = client.load_table_from_dataframe(
        df_bq, main_table_id,
        job_config=bigquery.LoadJobConfig(write_disposition="WRITE_APPEND")
    )
    job.result()
    logging.info(f"BigQuery write successful: {len(df_bq)} rows inserted")


# Similarly, update write_intermediate_insights_to_bq
def write_intermediate_insights_to_bq(df_results, df_platform_results, df_summarizer_results, ORG_TYPE, REGION,
                                      END_DATE, project_id, MARKETPLACE):
    """Write all intermediate insights to BigQuery intermediate table"""
    client = bigquery.Client(project=project_id)
    intermediate_table_id = f'{project_id}.CC_I2O_DATA_MART.llm_insights_audit'

    # Check if table exists, if not, create it
    try:
        client.get_table(intermediate_table_id)
        logging.info(f"Intermediate table {intermediate_table_id} exists, proceeding with data insertion")
    except Exception as e:
        # Table does not exist, so create it
        logging.warning(f"Intermediate table {intermediate_table_id} not found. Creating new table.")
        schema = [
            bigquery.SchemaField("org_type", "STRING"),
            bigquery.SchemaField("marketplace", "STRING"),
            bigquery.SchemaField("region", "STRING"),
            bigquery.SchemaField("period", "DATE"),
            bigquery.SchemaField("load_id", "TIMESTAMP"),
            bigquery.SchemaField("module_name", "STRING"),
            bigquery.SchemaField("reporting_range", "STRING"),
            bigquery.SchemaField("insight_group", "STRING"),
            bigquery.SchemaField("group_value", "STRING"),
            bigquery.SchemaField("group_rank", "INTEGER"),
            bigquery.SchemaField("insights", "STRING"),
            bigquery.SchemaField("input_tokens", "INTEGER"),
            bigquery.SchemaField("output_tokens", "INTEGER"),
            bigquery.SchemaField("total_tokens", "INTEGER"),
            bigquery.SchemaField("cost", "FLOAT"),
            bigquery.SchemaField("run_status", "STRING"),
        ]
        table = bigquery.Table(intermediate_table_id, schema=schema)
        table = client.create_table(table)
        logging.info(f"Created intermediate table {intermediate_table_id}")

    # Function to prepare data for BigQuery
    def prepare_insights_for_bq(df, module_name, insight_column):
        df_bq = df.copy()
        df_bq['org_type'] = ORG_TYPE
        df_bq['marketplace'] = MARKETPLACE
        df_bq['region'] = REGION
        df_bq['period'] = END_DATE
        df_bq['load_id'] = datetime.now(timezone.utc)
        df_bq['module_name'] = module_name
        df_bq['reporting_range'] = 'Daily'
        df_bq['insight_group'] = 'Product_code'
        df_bq['group_value'] = df_bq['product_id']
        df_bq['group_rank'] = df_bq.groupby('product_id').cumcount() + 1

        # Format insights as JSON string
        df_bq['insights'] = df_bq.apply(
            lambda row: json.dumps({"Insight": row[insight_column]}, ensure_ascii=False),
            axis=1
        )

        final_cols = [
            'org_type', 'marketplace', 'region', 'period', 'load_id', 'module_name',
            'reporting_range', 'insight_group', 'group_value', 'group_rank', 'insights'
        ]
        for col in ['input_tokens', 'output_tokens', 'total_tokens', 'cost', 'run_status']:
            if col not in df_bq.columns:
                df_bq[col] = 0 if col != 'run_status' else 'Failed'
        return df_bq[final_cols + ['input_tokens', 'output_tokens', 'total_tokens', 'cost', 'run_status']]

    # Function to prepare summarized data for BigQuery
    def prepare_summarized_for_bq(df, module_name):
        df_bq = df.copy()
        df_bq['org_type'] = ORG_TYPE
        df_bq['marketplace'] = MARKETPLACE
        df_bq['region'] = REGION
        df_bq['period'] = END_DATE
        df_bq['load_id'] = datetime.now(timezone.utc)
        df_bq['module_name'] = module_name
        df_bq['reporting_range'] = 'Daily'
        df_bq['insight_group'] = 'Product_code'
        df_bq['group_value'] = df_bq['product_id']
        df_bq['group_rank'] = df_bq.groupby('product_id').cumcount() + 1

        # Format insights as JSON string
        df_bq['insights'] = df_bq.apply(
            lambda row: json.dumps({"Header": row['header'], "Insight": row['insight']}, ensure_ascii=False),
            axis=1
        )

        final_cols = [
            'org_type', 'marketplace', 'region', 'period', 'load_id', 'module_name',
            'reporting_range', 'insight_group', 'group_value', 'group_rank', 'insights'
        ]
        # Check if token columns exist, if not add them with default values
        for col in ['input_tokens', 'output_tokens', 'total_tokens', 'cost', 'run_status']:
            if col not in df_bq.columns:
                df_bq[col] = 0 if col != 'run_status' else 'Failed'
        return df_bq[final_cols + ['input_tokens', 'output_tokens', 'total_tokens', 'cost', 'run_status']]

    # Process rule-based insights
    if not df_results.empty:
        df_rule_bq = prepare_insights_for_bq(df_results, 'Pricing - Reseller Rule Based', 'observations')
        rule_product_ids = df_rule_bq['group_value'].unique().tolist()

        if rule_product_ids:
            logging.info(
                f"Writing {len(df_rule_bq)} rule-based insights to intermediate table for {len(rule_product_ids)} products")

            # Delete existing rule-based data
            rule_product_ids_str = ','.join([f"'{pid}'" for pid in rule_product_ids])
            delete_rule_sql = f"""
            DELETE FROM `{intermediate_table_id}`
            WHERE period = '{END_DATE}' AND group_value IN ({rule_product_ids_str}) 
            AND module_name = 'Pricing - Reseller Rule Based'
            AND org_type = '{ORG_TYPE}'
            AND marketplace = '{MARKETPLACE}'
            AND region = '{REGION}'
            """
            client.query(delete_rule_sql).result()

            # Insert rule-based data
            job_rule = client.load_table_from_dataframe(
                df_rule_bq, intermediate_table_id,
                job_config=bigquery.LoadJobConfig(write_disposition="WRITE_APPEND")
            )
            job_rule.result()
            logging.info(f"Rule-based insights written to intermediate table: {len(df_rule_bq)} rows")

    # Process platform insights
    if not df_platform_results.empty:
        df_platform_bq = prepare_insights_for_bq(df_platform_results, 'Pricing - Platform LLM Based',
                                                 'platform_insights')
        platform_product_ids = df_platform_bq['group_value'].unique().tolist()

        if platform_product_ids:
            logging.info(
                f"Writing {len(df_platform_bq)} platform insights to intermediate table for {len(platform_product_ids)} products")

            # Delete existing platform data
            platform_product_ids_str = ','.join([f"'{pid}'" for pid in platform_product_ids])
            delete_platform_sql = f"""
            DELETE FROM `{intermediate_table_id}`
            WHERE period = '{END_DATE}' AND group_value IN ({platform_product_ids_str}) 
            AND module_name = 'Pricing - Platform LLM Based'
            AND org_type = '{ORG_TYPE}'
            AND marketplace = '{MARKETPLACE}'
            AND region = '{REGION}'
            """
            client.query(delete_platform_sql).result()

            # Insert platform data
            job_platform = client.load_table_from_dataframe(
                df_platform_bq, intermediate_table_id,
                job_config=bigquery.LoadJobConfig(write_disposition="WRITE_APPEND")
            )
            job_platform.result()
            logging.info(f"Platform insights written to intermediate table: {len(df_platform_bq)} rows")

    # Process summarized insights
    if not df_summarizer_results.empty:
        df_summarized_bq = prepare_summarized_for_bq(df_summarizer_results, 'Pricing LLM Insights Summary')
        summarized_product_ids = df_summarized_bq['group_value'].unique().tolist()

        if summarized_product_ids:
            logging.info(
                f"Writing {len(df_summarized_bq)} summarized insights to intermediate table for {len(summarized_product_ids)} products")

            # Delete existing summarized data
            summarized_product_ids_str = ','.join([f"'{pid}'" for pid in summarized_product_ids])
            delete_summarized_sql = f"""
            DELETE FROM `{intermediate_table_id}`
            WHERE period = '{END_DATE}' 
            AND group_value IN ({summarized_product_ids_str}) 
            AND module_name = 'Pricing LLM Insights Summary'
            AND org_type = '{ORG_TYPE}'
            AND marketplace = '{MARKETPLACE}'
            AND region = '{REGION}'
            """
            client.query(delete_summarized_sql).result()

            # Insert summarized data
            job_summarized = client.load_table_from_dataframe(
                df_summarized_bq, intermediate_table_id,
                job_config=bigquery.LoadJobConfig(write_disposition="WRITE_APPEND")
            )
            job_summarized.result()
            logging.info(f"Summarized insights written to intermediate table: {len(df_summarized_bq)} rows")


# --- DATA PREP ---
def fetch_and_prepare_data(start_date, end_date, org_type, brand, project_id, region, marketplace):
    start_dt = pd.to_datetime(start_date)
    end_dt = pd.to_datetime(end_date)
    logging.info(f"Fetching data for {start_dt.date()} to {end_dt.date()}")
    # Reseller
    reseller_query = f"""
    SELECT * 
    FROM `CC_I2O_DATA_MART.viz_reseller_filtered_detail`
    WHERE reporting_range = 'Hourly'
    AND period BETWEEN DATE('{start_dt.date()}') AND DATE('{end_dt.date()}')
    AND reseller_name != 'Amazon_Resale'
    """
    df_reseller = get_bq_df(reseller_query, project_id)
    logging.info(f"Reseller data loaded: {len(df_reseller)} rows")
    df_reseller.rename(columns={
        'scrape_timestamp': 'Period',
        'product_code': 'Product ID',
        'reseller_price': 'reseller_price',
        'reseller_name': 'reseller_name',
        'marketplace': 'platform',
        'reseller_rating': 'reseller_rating',
        'count_of_reviews': 'reseller_review_count'
    }, inplace=True)
    df_reseller['Period'] = pd.to_datetime(df_reseller['Period'], errors='coerce')
    df_reseller['rounded_datetime'] = df_reseller['Period'].dt.floor('h')
    df_reseller['reseller_key'] = df_reseller['Product ID'].astype(str) + df_reseller['rounded_datetime'].astype(str)
    df_reseller.columns = df_reseller.columns.str.strip().str.lower().str.replace(" ", "_")

    # Amazon/Brand price
    if org_type == 'Amazon_1PP':
        df_amz_price = df_reseller[(df_reseller['reseller_name'] == 'Amazon.com')][
            ['rounded_datetime', 'product_id', 'reseller_price']]
    else:
        df_amz_price = df_reseller[(df_reseller['reseller_name'] == brand)][
            ['rounded_datetime', 'product_id', 'reseller_price']]
    df_amz_price = df_amz_price.drop_duplicates()
    df_amz_price['amz_key'] = df_amz_price["product_id"].astype(str) + df_amz_price["rounded_datetime"].astype(str)

    # BBX
    query_bbx = f"""
    SELECT
        input_asin ,
        current_buybox_price,
        buybox_price_availability AS buybox_status,
        current_buybox_winner,
        current_buybox_winner_reseller_status AS current_buy_box_winner_status,
        discount_percentage AS `discount_%`,
        marketplace,
        TIMESTAMP_TRUNC(scrape_timestamp, HOUR) AS rounded_datetime,
        DATE(scrape_timestamp) AS rounded_date
    FROM `CC_I2O_DATA_MART.viz_bbx_filtered_detail`
    WHERE 
        reporting_range = 'Hourly'
        AND period BETWEEN DATE('{start_dt.date()}') AND DATE('{end_dt.date()}')
        and input_asin like 'B%'
    """
    df_bbx = get_bq_df(query_bbx, project_id)
    logging.info(f"Buybox data loaded: {len(df_bbx)} rows")
    df_bbx.rename(columns={
        'input_asin': 'product_id',
    }, inplace=True)

    # Cross join to ensure all combinations
    base = df_bbx[['product_id', 'rounded_datetime']].drop_duplicates()
    marketplaces = df_bbx['marketplace'].unique()
    base['key'] = 1
    marketplace_df = pd.DataFrame({'marketplace': marketplaces})
    marketplace_df['key'] = 1
    full_grid = base.merge(marketplace_df, on='key').drop('key', axis=1)

    # Merge full grid back with original data
    df_merge = full_grid.merge(
        df_bbx[['product_id', 'rounded_datetime', 'marketplace', 'current_buybox_price', 'buybox_status',
                'current_buybox_winner', 'current_buy_box_winner_status', 'discount_%', 'rounded_date']],
        on=['product_id', 'rounded_datetime', 'marketplace'],
        how='left'
    )

    # # Smart fill of base fields
    agg_dict = {
        'buybox_status': lambda x: x.dropna().iloc[0] if len(x.dropna()) else None,
        'current_buybox_winner': lambda x: x.dropna().iloc[0] if len(x.dropna()) else None,
        'current_buy_box_winner_status': lambda x: x.dropna().iloc[0] if len(x.dropna()) else None,
        'discount_%': lambda x: x.dropna().iloc[0] if len(x.dropna()) else None,
        'current_buybox_price': lambda x: x.dropna().iloc[0] if len(x.dropna()) else None,
    }

    filled_merge = df_merge.groupby(
        ['product_id', 'rounded_datetime', 'rounded_date']
    ).agg(agg_dict).reset_index()

    # Pivot only on current_buybox_price
    pivot_price = df_merge.pivot_table(
        index=['product_id', 'rounded_datetime', 'rounded_date'],
        columns='marketplace',
        values='current_buybox_price',
        aggfunc='first'
    ).reset_index()

    # Final dataset
    pivot_df = filled_merge.merge(pivot_price, on=['product_id', 'rounded_datetime', 'rounded_date'], how='left')

    # Smart fill of base fields - removed from above
    # agg_dict = {
    #     'buybox_status': lambda x: x.dropna().iloc[0] if len(x.dropna()) else None,
    #     'current_buybox_winner': lambda x: x.dropna().iloc[0] if len(x.dropna()) else None,
    #     'current_buy_box_winner_status': lambda x: x.dropna().iloc[0] if len(x.dropna()) else None,
    #     'discount_%': lambda x: x.dropna().iloc[0] if len(x.dropna()) else None,
    #     'current_buybox_price': lambda x: x.dropna().iloc[0] if len(x.dropna()) else None,
    # }
    pivot_df.columns.name = None
    pivot_df.rename(columns={col: col.lower() if isinstance(col, str) else col for col in pivot_df.columns},
                    inplace=True)

    # Add Amazon and Walmart columns
    query_reseller = f"""
    SELECT
        product_code AS product_id,
        reseller_price,
        reseller_name,
        TIMESTAMP_TRUNC(scrape_timestamp, HOUR) AS rounded_datetime
    FROM `CC_I2O_DATA_MART.viz_reseller_filtered_detail`
    WHERE
        reporting_range = 'Hourly'
        AND period BETWEEN DATE('{start_dt.date()}') AND DATE('{end_dt.date()}')
        AND reseller_name != 'Amazon_Resale'
    """
    df_reseller2 = get_bq_df(query_reseller, project_id)
    # df_amazon = df_reseller2[df_reseller2['reseller_name'] == 'Amazon.com'][['product_id', 'rounded_datetime', 'reseller_price']]
    if org_type == 'Amazon_1PP':
        df_amazon = df_reseller2[(df_reseller2['reseller_name'] == 'Amazon.com')][
            ['product_id', 'rounded_datetime', 'reseller_price']]
    else:
        df_amazon = df_reseller2[(df_reseller2['reseller_name'] == brand)][
            ['product_id', 'rounded_datetime', 'reseller_price']]
    df_amazon.rename(columns={'reseller_price': 'amazon'}, inplace=True)
    pivot_df = pivot_df.drop(columns=['amazon'], errors='ignore')
    pivot_df = pivot_df.merge(df_amazon, on=['product_id', 'rounded_datetime'], how='left')
    df_walmart = df_reseller2[df_reseller2['reseller_name'] == 'Walmart.com'][
        ['product_id', 'rounded_datetime', 'reseller_price']]
    df_walmart.rename(columns={'reseller_price': 'walmart'}, inplace=True)
    pivot_df = pivot_df.drop(columns=['walmart'], errors='ignore')
    pivot_df = pivot_df.merge(df_walmart, on=['product_id', 'rounded_datetime'], how='left')

    # MAP
    query_map = f"""
    SELECT
        product_code AS product_id,
        map,
        TIMESTAMP_TRUNC(scrape_timestamp, HOUR) AS rounded_datetime,
        DATE(scrape_timestamp) AS rounded_date
    FROM (
        SELECT *,
               ROW_NUMBER() OVER (
                   PARTITION BY product_code, TIMESTAMP_TRUNC(scrape_timestamp, HOUR)
                   ORDER BY scrape_timestamp DESC
               ) AS rn
        FROM `CC_I2O_DATA_MART.viz_reseller_filtered_detail`
        WHERE
            reporting_range = 'Hourly'
            AND period BETWEEN DATE('{start_dt.date()}') AND DATE('{end_dt.date()}')
            AND reseller_name != 'Amazon_Resale'
    )
    WHERE rn = 1
    """
    df_map = get_bq_df(query_map, project_id)
    pivot_df = pivot_df.merge(df_map[['product_id', 'rounded_date', 'map']],
                              on=['product_id', 'rounded_date'], how='left')

    # --- Add short_name column from product master ---
    query_shortname = f"""
        SELECT
            product_code,
            short_name,
            brand,
            category,
            product_title
        FROM
            CC_I2O_DATA_REPO.final_product_master_filtered
        WHERE
            region='{region}'
            AND marketplace = '{marketplace}'
            AND master_enabled = TRUE
            AND org_type='{org_type}'
    """
    df_shortname = get_bq_df(query_shortname, project_id)
    df_shortname = df_shortname.rename(columns={'product_code': 'product_id'})
    pivot_df = pivot_df.merge(
        df_shortname[['product_id', 'short_name']],
        on='product_id',
        how='left'
    )

    fixed_columns = [
        'product_id', 'short_name', 'current_buybox_price', 'buybox_status',
        'current_buybox_winner', 'current_buy_box_winner_status',
        'discount_%', 'rounded_datetime', 'rounded_date', 'map'
    ]
    marketplace_cols = sorted([col for col in pivot_df.columns if col not in fixed_columns])
    final_df = pivot_df[fixed_columns + marketplace_cols]
    df_pap_bbx_final_7days = final_df

    # --- Add inventory columns for all resellers ---
    df_inventory = df_reseller[
        ['product_id', 'rounded_datetime', 'reseller_name', 'reseller_inventory']].drop_duplicates()
    # # Get dtype and tz info from the main DataFrame
    # main_dt = df_pap_bbx_final_7days['rounded_datetime']
    # inv_dt = pd.to_datetime(df_inventory['rounded_datetime'])

    # if hasattr(main_dt.dtype, 'tz') and main_dt.dtype.tz is not None:
    #     # main is timezone-aware, so localize inventory to UTC (or the same tz)
    #     inv_dt = inv_dt.dt.tz_localize(main_dt.dtype.tz)
    # else:
    #     # main is timezone-naive, so remove tz from inventory
    #     inv_dt = inv_dt.dt.tz_localize(None)

    # df_inventory['rounded_datetime'] = inv_dt
    # Merge inventory directly for the current buybox winner
    df_pap_bbx_final_7days = df_pap_bbx_final_7days.merge(
        df_inventory,
        left_on=['product_id', 'rounded_datetime', 'current_buybox_winner'],
        right_on=['product_id', 'rounded_datetime', 'reseller_name'],
        how='left'
    )
    # Optionally drop the extra 'reseller_name' column after merge
    df_pap_bbx_final_7days = df_pap_bbx_final_7days.drop(columns=['reseller_name'])

    # Data quality summary
    unique_products = df_pap_bbx_final_7days['product_id'].nunique()
    unique_dates = df_pap_bbx_final_7days['rounded_date'].nunique()
    logging.info(f"Final dataset: {len(df_pap_bbx_final_7days)} rows, {unique_products} products, {unique_dates} dates")

    df_pap_bbx_final_7days.to_csv(f'multi_v3_{project_id}_df_pap_bbx_final_7days.csv', index=False)
    logging.info(
        f"Data preparation complete: {df_pap_bbx_final_7days.shape[0]} rows, {df_pap_bbx_final_7days.shape[1]} columns")
    return df_pap_bbx_final_7days, df_reseller


# --- RULE-BASED INSIGHTS ---
def generate_rule_based_insights(df_pap_bbx_final_7days, product, df_reseller, project_id, region):
    # Calculate price changes and MAP violations for a single product
    df = df_pap_bbx_final_7days.copy()
    df = df.sort_values(by=["product_id", "rounded_datetime"]).reset_index(drop=True)
    df["prev_price"] = df.groupby("product_id")["current_buybox_price"].shift(1)
    df["price_diff"] = df["current_buybox_price"] - df["prev_price"]
    df["price_change"] = df["price_diff"].apply(lambda x: "Drop" if x < 0 else ("Increase" if x > 0 else "No Change"))
    df['map_violation'] = df.apply(lambda x: "Yes" if x["current_buybox_price"] < x["map"] else "No", axis=1)
    latest_date = df["rounded_date"].max()

    # Fetch RTS and lost sales
    sql_rts = f"""
    SELECT 
        week, reseller_name, reseller_threat_score 
        FROM `CC_I2O_DATA_MART.viz_reseller_threat_score`  
        WHERE region = '{region}' 
        order by week desc
    """
    df_rts = pandas_gbq.read_gbq(sql_rts, project_id=project_id)
    sql_lostsales = f"""
    SELECT product_code, period, reseller_name, lost_sales
    FROM `CC_I2O_DATA_MART.viz_lost_sales`
    WHERE period = (
        SELECT MAX(period) FROM `CC_I2O_DATA_MART.viz_lost_sales`
    )
    AND region = '{region}'
    """
    df_lostsales = pandas_gbq.read_gbq(sql_lostsales, project_id=project_id)

    observations = []
    # df_latest_day = df[(df["rounded_date"] == latest_date) & (df['product_id'] == product)]
    # df_bbx_lost = df_latest_day[df_latest_day['buybox_status'] == 'Lost Buy Box']
    # bbx_lost_count = len(df_bbx_lost['product_id'])
    # bbx_lost_perc = (len(df_bbx_lost['product_id'])/len(df_latest_day['product_id'])) * 100 if len(df_latest_day['product_id']) > 0 else 0
    # if bbx_lost_count > 0:
    #     resellers = df_bbx_lost['current_buybox_winner'].unique()
    #     if (df_latest_day[df_latest_day['buybox_status'] == 'Buy Box Retained'].shape[0] == 0):
    #         obs1 = f"Yesterday, i.e. On {latest_date}, Amazon never won buy box. It has lost buy box to an unatherized seller(s): {resellers}."
    #     else:
    #         obs1 = f"Yesterday, i.e. On {latest_date}, Amazon has lost buy box {bbx_lost_perc}% of times to an unatherized seller(s): {resellers}."
    #     observations.append(obs1)
    #     df_price_drop = df_bbx_lost[df_bbx_lost['price_change'] == 'Drop']
    #     price_drop_resellers = df_price_drop['current_buybox_winner'].unique()
    #     if len(price_drop_resellers) > 0:
    #         obs2 = f"Among them, {price_drop_resellers} dropped price to win bbx."
    #     else:
    #         obs2 = f"No reseller dropped price to win bbx."
    #     observations.append(obs2)
    #     for reseller in resellers:
    #         df_reseller_7days = df[df["current_buybox_winner"] == reseller]
    #         bbx_win_count = df_reseller_7days.shape[0]
    #         bbx_win_products = df_reseller_7days['product_id'].unique()
    #         bbx_price_drop_win_count = df_reseller_7days[df_reseller_7days["price_change"] == "Drop"].shape[0]
    #
    #         # Calculate win percentage on products where price dropped
    #         total_data_len = len(df_pap_bbx_final_7days[df_pap_bbx_final_7days['product_id'].isin(bbx_win_products)])
    #         if total_data_len > 0:
    #             bbx_win_perc = (bbx_price_drop_win_count / total_data_len) * 100
    #         else:
    #             bbx_win_perc = 0
    #
    #         df_latest_day_all_prod = df[df["rounded_date"] == latest_date]
    #         other_products_own = df_latest_day_all_prod.loc[
    #             (df_latest_day_all_prod['current_buybox_winner'] == reseller) &
    #             (df_latest_day_all_prod['product_id'] != product),
    #             'product_id'
    #         ].unique()
    #         if len(other_products_own) > 0:
    #             obs3 = f" Reseller '{reseller}' won for other products {list(other_products_own)} yesterday. Also, during last 7 days, he won the buy box {bbx_win_perc}% times for products {bbx_win_products}, among which he dropped prices {bbx_price_drop_win_count} times. "
    #             observations.append(obs3)
    #         else:
    #             obs3 = f"Reseller '{reseller}' did not win for any other products yesterday. But during last 7 days, he won the buy box {bbx_win_perc}5 times for products {bbx_win_products}, among which he dropped prices {bbx_price_drop_win_count} times. "
    #             observations.append(obs3)
    #         map_count = df_reseller_7days[(df_reseller_7days['map_violation'] == "Yes") & (df_reseller_7days['product_id'] == product)].shape[0]
    #         if map_count > 0:
    #             obs10 = f"The reseller '{reseller}' violated map for {map_count} times during past 7 days"
    #             observations.append(obs10)
    #         sum_prod_lstd_today = len(df_reseller['product_id'][(df_reseller["reseller_name"] == reseller) & (df_reseller['rounded_datetime'].dt.date == latest_date)].unique())
    #         if sum_prod_lstd_today > 0:
    #             obs8 = f"As of yesterday, the Reseller '{reseller}' still had {sum_prod_lstd_today} active product listings"
    #             observations.append(obs8)
    #         other_plt = df_reseller['platform'][(df_reseller["reseller_name"] == reseller) & (df_reseller["platform"] != 'Amazon')].unique()
    #         other_plt_count = len(other_plt)
    #         if other_plt_count > 0:
    #             obs9 = f" The reseller '{reseller}' is also present in other platforms like {other_plt}"
    #             observations.append(obs9)
    #         ratings = np.average(df_reseller['reseller_rating'][(df_reseller["reseller_name"] == reseller) & (df_reseller["product_id"] == product)])
    #         reviews = np.average(df_reseller['reseller_review_count'][(df_reseller["reseller_name"] == reseller) & (df_reseller["product_id"] == product)])
    #         if (ratings > 0) and (reviews > 0):
    #             obs7 = f"The ratings and reviews of the reseller '{reseller}' are {ratings} and {reviews} respectively"
    #             observations.append(obs7)
    #         if df_lostsales.shape[0] > 0:
    #             try:
    #                 df_lostsales_fld = df_lostsales[(df_lostsales['product_code'].isin(bbx_win_products)) & (df_lostsales['reseller_name'] == reseller)]
    #                 sum_lost_sales = df_lostsales_fld['lost_sales'].sum()
    #                 obs4 = f"A total of ${sum_lost_sales} lost sales that {reseller} is causing for products {bbx_win_products} for past week."
    #                 observations.append(obs4)
    #             except:
    #                 pass
    #         try:
    #             inventory_col = f"reseller_inventory"
    #             if inventory_col in df.columns:
    #                 df_inventory = df[
    #                     # (df['product_id'].isin(bbx_win_products)) &
    #                     # (df['current_buybox_winner'] == reseller) &
    #                     (df['reseller_name'] == reseller)
    #                 ][['rounded_datetime', 'product_id', inventory_col, 'amazon']]
    #                 curr_reseller_prod_listed = df_inventory['product_id'].nunique()
    #                 df_inventory = df_inventory.sort_values('rounded_datetime', ascending=False)
    #                 df_inventory_srtd = df_inventory.groupby('product_id').first().reset_index()
    #                 df_inventory_srtd['inventory_worth'] = df_inventory_srtd[inventory_col].fillna(0) * df_inventory_srtd['amazon'].fillna(0)
    #                 inventory_units = df_inventory_srtd[inventory_col].sum()
    #                 inventory_worth = df_inventory_srtd['inventory_worth'].sum()
    #                 obs5 = f"Reseller '{reseller}' still has inventory of {inventory_units} units, worth of ${inventory_worth} for {curr_reseller_prod_listed} products."   #  {bbx_win_products}
    #                 observations.append(obs5)
    #         except Exception as e:
    #             logging.warning(f"Inventory logic failed for reseller {reseller}: {e}")
    #             pass
    #         if df_rts.shape[0] > 0:
    #             try:
    #                 cur_rts = df_rts['reseller_threat_score'][df_rts['reseller_name'] == reseller].iloc[0]
    #                 prev_rts = df_rts['reseller_threat_score'][df_rts['reseller_name']== reseller].iloc[1]
    #                 obs6 = f"For {reseller}, the previous threat score was {prev_rts} and the current threat score is {cur_rts}."
    #                 observations.append(obs6)
    #             except:
    #                 pass
    # else:
    #     return {
    #         "product_id": product,
    #         "observations": f"no buy box loss is reported yesterday i.e. on {latest_date}.",
    #         "analysis_required": "No"
    #     }
    # return {
    #     "product_id": product,
    #     "observations": ".".join(observations),
    #     "analysis_required": "Yes"
    # }

    df_latest_day = df[(df["rounded_date"] == latest_date) & (df['product_id'] == product)]
    # print(df_latest_day)
    # 1. question
    df_bbx_lost = df_latest_day[df_latest_day['buybox_status'] == 'Lost Buy Box']
    bbx_lost_count = len(df_bbx_lost['product_id'])
    bbx_lost_perc = int((len(df_bbx_lost['product_id']) / len(df_latest_day['product_id'])) * 100)
    if bbx_lost_count > 0:
        resellers = df_bbx_lost['current_buybox_winner'].unique()
        # reseller = ",".join(reseller)
        if (df_latest_day[df_latest_day['buybox_status'] == 'Buy Box Retained'].shape[0] == 0):
            obs1 = f"Yesterday, i.e. On {latest_date}, Amazon never won buy box. It has lost buy box to an unauthorized seller(s): {resellers}."
            # print(f"Yesterday, i.e. On {latest_date}, Amazon has lost buy box {bbx_lost_count} times to an unauthorized seller(s): {resellers}.")
        else:
            obs1 = f"Yesterday, i.e. On {latest_date}, Amazon has lost buy box {bbx_lost_perc}% of times to an unauthorized seller(s): {resellers}."
        observations.append(obs1)
        df_price_drop = df_bbx_lost[df_bbx_lost['price_change'] == 'Drop']
        price_drop_resellers = df_price_drop['current_buybox_winner'].unique()
        # print(f"Among them, {price_drop_resellers} dropped price to win bbx.")
        if len(price_drop_resellers) > 0:
            obs2 = f"Among them, {price_drop_resellers} dropped price to win bbx."
        else:
            obs2 = f"No reseller dropped price to win bbx."
        observations.append(obs2)

        for reseller in resellers:
            # Filter data for the reseller in the last 7 days
            df_reseller_7days = df[df["current_buybox_winner"] == reseller]
            # Count how many times this reseller won BBX during the last 7 days
            bbx_win_count = df_reseller_7days.shape[0]
            bbx_win_products = df_reseller_7days['product_id'].unique()
            bbx_price_drop_win_count = df_reseller_7days[df_reseller_7days["price_change"] == "Drop"].shape[0]
            # bbx win per over 7 days
            total_data_len = len(df[df['product_id'].isin(bbx_win_products)])
            if total_data_len > 0:
                bbx_win_perc = (bbx_price_drop_win_count / total_data_len) * 100
            else:
                bbx_win_perc = 0

            df_latest_day_all_prod = df[df["rounded_date"] == latest_date]

            # Find other products on the latest day where reseller won BBX (excluding current product)
            other_products_own = df_latest_day_all_prod.loc[
                (df_latest_day_all_prod['current_buybox_winner'] == reseller) &
                (df_latest_day_all_prod['product_id'] != product),
                'product_id'
            ].unique()

            if len(other_products_own) > 0:
                # print(f" Reseller '{reseller}' won for other products {list(other_products_own)} yesterday. Also, during last 7 days, he won the buy box {bbx_win_count} times for products {bbx_win_products}, among which he dropped prices {bbx_price_drop_win_count} times. ")
                # print(f"Reseller '{reseller}' won the buy box {bbx_price_drop_win_count} times by dropping prices in the last 7 days")
                obs3 = f" Reseller '{reseller}' won for {len(list(other_products_own))} other products yesterday. Also, during last 7 days, he won the buy box {bbx_win_perc}% times for {len(bbx_win_products)} products, among which he dropped prices {bbx_price_drop_win_count} times."
                observations.append(obs3)
            else:
                # print(f"Reseller '{reseller}' did not win for any other products yesterday. But during last 7 days, he won the buy box {bbx_win_count} times for products {bbx_win_products}, among which he dropped prices {bbx_price_drop_win_count} times. ")
                # print(f"Reseller '{reseller}' won the buy box {bbx_price_drop_win_count} times by dropping prices in the last 7 days")
                obs3 = f"Reseller '{reseller}' did not win for any other products yesterday. But during last 7 days, he won the buy box {bbx_win_perc}% times for {len(bbx_win_products)} products, among which he dropped prices {bbx_price_drop_win_count} times."
                observations.append(obs3)

            # Lost sales
            if df_lostsales.shape[0] > 0:
                try:
                    df_lostsales_fld = df_lostsales[(df_lostsales['product_code'].isin(bbx_win_products)) & (
                                df_lostsales['reseller_name'] == reseller)]
                    sum_lost_sales = df_lostsales_fld['lost_sales'].sum()
                    if sum_lost_sales > 0:
                        obs4 = f"A total of ${sum_lost_sales} lost sales that {reseller} is causing for those {len(bbx_win_products)} products over past week."
                        observations.append(obs4)
                    else:
                        pass
                except:
                    log.error(f"Error computing lost sales for {reseller}: {e}")
            else:
                pass

            # MAP violations
            map_count = df_reseller_7days[
                (df_reseller_7days['map_violation'] == "Yes") & (df_reseller_7days['product_id'] == product)].shape[0]
            if map_count > 0:
                obs10 = f"The reseller '{reseller}' violated MAP(Minimum Advertised Price) for {map_count} times during past 7 days"
            else:
                pass

            # Total products listings of the reseller irrespective of bbx wins
            sum_prod_lstd_today = len(df_reseller['product_id'][(df_reseller["reseller_name"] == reseller) & (
                        df_reseller['rounded_datetime'].dt.date == latest_date)].unique())
            # sum_prod_lstd_today = len(df['product_id'][(df["reseller_name"] == reseller) & (df['rounded_datetime'].dt.date == latest_date)].unique())
            if sum_prod_lstd_today > 0:
                obs8 = f"As of yesterday, the Reseller '{reseller}' still had {sum_prod_lstd_today} active product listings"
                observations.append(obs8)
            else:
                pass

            # Inventory
            try:
                inventory_col = "reseller_inventory"
                df_inventory = df[['rounded_datetime', 'product_id', 'current_buybox_winner', inventory_col, 'amazon']][
                    (df['reseller_name'] == reseller)]
                df_inventory = df_inventory.sort_values('rounded_datetime', ascending=False)
                df_inventory_srtd = df_inventory.groupby('product_id').max('rounded_datetime').reset_index()
                df_inventory_srtd['inventory_worth'] = df_inventory_srtd[inventory_col] * df_inventory_srtd['amazon']
                inventory_units = df_inventory_srtd[inventory_col].sum()
                inventory_worth = df_inventory_srtd['inventory_worth'].sum()
                obs5 = f"Reseller '{reseller}' still has inventory of {inventory_units} units, worth of ${int(inventory_worth)} for those {sum_prod_lstd_today} product listings."
                observations.append(obs5)
            except:
                pass

                # reseller presense on other platforms
            other_plt = df_reseller['platform'][
                (df_reseller["reseller_name"] == reseller) & (df_reseller["platform"] != 'Amazon')].unique()

            other_plt_count = len(other_plt)
            if other_plt_count > 0:
                obs9 = f" The reseller '{reseller}' is also present in other platforms like {other_plt}"
                observations.append(obs9)
            else:
                pass

            # Reseller ratings and reviews
            ratings = np.average(df_reseller['reseller_rating'][(df_reseller["reseller_name"] == reseller) & (
                        df_reseller["product_id"] == product)])
            reviews = np.average(df_reseller['reseller_review_count'][(df_reseller["reseller_name"] == reseller) & (
                        df_reseller["product_id"] == product)])
            if (ratings > 0) and (reviews > 0):
                obs7 = f"The ratings and reviews of the reseller '{reseller}' are {ratings} and {int(reviews)} respectively"
                observations.append(obs7)
            else:
                pass

            # threat score
            if df_rts.shape[0] > 0:
                try:
                    cur_rts = df_rts['reseller_threat_score'][df_rts['reseller_name'] == reseller].iloc[0]
                    prev_rts = df_rts['reseller_threat_score'][df_rts['reseller_name'] == reseller].iloc[1]
                    obs6 = f"For {reseller}, the previous threat score was {int(prev_rts)} and the current threat score is {int(cur_rts)}."
                    observations.append(obs6)
                except:
                    pass
            else:
                pass

        # Append to result
        return {
            "product_id": product,
            "observations": ".".join(observations),
            "analysis_required": "Yes"
        }

    else:
        # print("no buybox loss")
        return {
            "product_id": product,
            "observations": f"no buy box loss is reported yesterday i.e. on {latest_date}.",
            "analysis_required": "No"
        }


# --- LLM PLATFORM INSIGHTS ---
def run_platform_insights(model, platform_instructions, product_id, product_map, latest_date, dataset):
    agent_platform = Agent(
        model=model,
        description="You are an excellent pricing analyst in ecommerce domain",
        goal="Analyze data and provide insights",
        # tools=[ReasoningTools(think=True, analyze=True, add_instructions=True, add_few_shot=True)],
        instructions=platform_instructions,
        memory=False,
        # debug_mode=True
    )
    prompt_platform = (
        f"You are having pricing data from {latest_date} to past 7 days backwards.\n"
        f"The minimum advertised price of the {product_id} is {product_map}.\n"
        f"Here is the pricing data {dataset}."
    )

    # Log prompt length for debugging
    prompt_length = len(prompt_platform)
    logging.info(f"Platform prompt length for {product_id}: {prompt_length} characters")

    # Analyze prompt components for debugging token consistency
    instructions_length = len(platform_instructions)
    base_prompt_length = len(
        f"You are having pricing data from {latest_date} to past 7 days backwards.\nThe minimum advertised price of the {product_id} is {product_map}.\nHere is the pricing data {dataset}.")
    logging.info(
        f"Platform prompt breakdown for {product_id}: instructions={instructions_length}, base_prompt={base_prompt_length}, total={prompt_length}")

    try:
        platform_response = agent_platform.run(prompt_platform)
        metrics = platform_response.metrics
        platform_content = platform_response.content
        run_status = "Success" if platform_content else "Failed"
        # print('975', run_status)
        # print('976', platform_content)
        # Log token information for debugging
        logging.info(
            f"Platform tokens for {product_id}: input={metrics['input_tokens'][0]}, output={metrics['output_tokens'][0]}, total={metrics['total_tokens'][0]}")
        run_status = "Failed"
    except Exception as e:
        metrics = {'input_tokens': [0], 'output_tokens': [0], 'total_tokens': [0]}
        run_status = "Failed"
        platform_content = str(e)
        logging.error(f"Platform insights failed for {product_id}: {e}")

    return {
        'product_id': product_id,
        'platform_insights': platform_content,
        'input_tokens': metrics['input_tokens'][0],
        'output_tokens': metrics['output_tokens'][0],
        'total_tokens': metrics['total_tokens'][0],
        'module': 'Platform_llm_insights',
        'cost': metrics['output_tokens'][0] * GEMINI_COST_OUTPUT + (
                    metrics['total_tokens'][0] - metrics['output_tokens'][0]) * GEMINI_COST_INPUT,
        'run_status': run_status
    }


def generate_platform_insights(df_pap_bbx_final_7days, product, valid_cols, latest_date, model, platform_instructions):
    df_llm = df_pap_bbx_final_7days[df_pap_bbx_final_7days['product_id'] == product]
    columns_order = ['product_id', 'rounded_datetime', 'current_buybox_price', 'buybox_status',
                     'current_buybox_winner', 'map',
                     'current_buy_box_winner_status', 'discount_%'] + valid_cols[0:-3]
    # Remove duplicates while preserving order
    columns_order = list(dict.fromkeys(columns_order))
    df_llm = df_llm[columns_order]
    product_map = df_llm['map'].unique()
    product_id = df_llm['product_id'].unique()
    df_llm.drop(columns=['product_id', 'map'], inplace=True)

    # Log data size for debugging
    logging.info(f"Platform data for {product}: {df_llm.shape[0]} rows, {df_llm.shape[1]} columns")

    platform_response = run_platform_insights(
        model=model,
        platform_instructions=platform_instructions,
        product_id=product_id,
        product_map=product_map,
        latest_date=latest_date,
        dataset=df_llm
    )
    return {
        'product_id': product,
        'platform_insights': platform_response.content
    }


def generate_summarized_insights(df_results, df_res_plt_results, product, latest_date, model, summerizer_instructions):
    from pydantic import BaseModel
    from typing import List
    class SectionInsight(BaseModel):
        section_heading: str
        insights: str

    class InsightsList(BaseModel):
        sections: List[SectionInsight]

    reseller_insights = df_results[df_results['product_id'] == product]['observations'].iloc[0]
    platform_insights = df_res_plt_results[df_res_plt_results['product_id'] == product]['platform_insights'].iloc[0]
    agent_summarizer = Agent(
        model=model,
        description="You are an excellent pricing analyst in ecommerce domain",
        goal="Analyze data and provide business grade summarized insights",
        # tools=[ReasoningTools(think=True, analyze=True, add_instructions=True, add_few_shot=True)],
        instructions=summerizer_instructions,
        # debug_mode=True,
        response_model=InsightsList,
        memory=False
    )
    prompt_summarizer = (
        f"You are having responses of 2 individual agents for a product {product}.\n"
        f"Those responses were generated by considering data from yesterday {latest_date} to past 7 days backwards.Your task is to provide business grade summaries.\n"
        f"Here is the data for resellers {reseller_insights}.\n"
        f"Here is the data for platforms.{platform_insights}.\n"
    )

    # Log prompt length for debugging
    prompt_length = len(prompt_summarizer)
    logging.info(f"Summarizer prompt length for {product}: {prompt_length} characters")

    try:
        summarizer_response = agent_summarizer.run(prompt_summarizer)
        metrics = summarizer_response.metrics
        run_status = "Success" if summarizer_response.content else "Failed"
        #print('1066', run_status)
        #print('1067', summarizer_response.content)
        # Log token information for debugging
        logging.info(
            f"Summarizer tokens for {product}: input={metrics['input_tokens'][0]}, output={metrics['output_tokens'][0]}, total={metrics['total_tokens'][0]}")

        summarizer_results = []
        # Debug print to see what the LLM is returning
        #print('LLM section headings:', [s.section_heading for s in summarizer_response.content.sections])
        # Always expect three fixed section headers
        fixed_headers = [
            "What happened yesterday",
            "Reseller Impact",
            "Cross Platform Dynamics"
        ]

        def normalize_header(header):
            return header.strip().lower()

        # Map the LLM output to fixed headers, fallback to empty string if missing
        section_map = {normalize_header(s.section_heading): s.insights for s in summarizer_response.content.sections}
        for header in fixed_headers:
            summarizer_results.append({
                'product_id': product,
                'header': header,
                'insight': section_map.get(normalize_header(header), ""),
                'input_tokens': metrics['input_tokens'][0],
                'output_tokens': metrics['output_tokens'][0],
                'total_tokens': metrics['total_tokens'][0],
                'cost': metrics['output_tokens'][0] * GEMINI_COST_OUTPUT + (
                            metrics['total_tokens'][0] - metrics['output_tokens'][0]) * GEMINI_COST_INPUT,
                'run_status': run_status
            })
    except Exception as e:
        #print(1100)
        metrics = {'input_tokens': [0], 'output_tokens': [0], 'total_tokens': [0]}
        run_status = "Failed"
        logging.error(f"Summarizer failed for {product}: {e}")
        summarizer_results = []
        fixed_headers = [
            "What happened yesterday",
            "Reseller Impact",
            "Cross Platform Dynamics"
        ]
        for header in fixed_headers:
            summarizer_results.append({
                'product_id': product,
                'header': header,
                'insight': f"Error summarizing product: {e}",
                'input_tokens': metrics['input_tokens'][0],
                'output_tokens': metrics['output_tokens'][0],
                'total_tokens': metrics['total_tokens'][0],
                'cost': 0,
                'run_status': run_status
            })
    return summarizer_results


# --- PARALLEL PROCESSING FUNCTIONS ---
def process_single_product(product, df_pap_bbx_final_7days, df_reseller, PROJECT_ID, REGION,
                           valid_cols, latest_date, model, platform_instructions):
    """Process a single product with both rule-based and platform insights"""
    logging.info(f"Processing product: {product}")

    # Generate rule-based insights
    rule_result = generate_rule_based_insights(
        df_pap_bbx_final_7days, product, df_reseller, PROJECT_ID, REGION
    )

    # Generate platform insights
    platform_result = run_platform_insights(
        model=model,
        platform_instructions=platform_instructions,
        product_id=product,
        product_map=df_pap_bbx_final_7days[df_pap_bbx_final_7days['product_id'] == product]['map'].iloc[0],
        latest_date=latest_date,
        dataset=df_pap_bbx_final_7days
    )

    return {
        'product': product,
        'rule_result': rule_result,
        'platform_result': platform_result
    }


def process_single_product_summary(product, df_results, df_res_plt_results, latest_date,
                                   model, summerizer_instructions):
    """Process summarization for a single product"""
    logging.info(f"Summarizing insights for product: {product}")
    summary = generate_summarized_insights(
        df_results, df_res_plt_results, product, latest_date, model, summerizer_instructions
    )
    return summary


def process_with_retry(product, df_pap_bbx_final_7days, df_reseller, PROJECT_ID, REGION,
                      valid_cols, latest_date, model, platform_instructions, max_retries=3):
    """Retry processing a product (Rule based and Platform insights) up to max_retries if run_status is Failed."""
    for attempt in range(1, max_retries + 1):
        result = process_single_product(
            product,
            df_pap_bbx_final_7days,
            df_reseller,
            PROJECT_ID,
            REGION,
            valid_cols,
            latest_date,
            model,
            platform_instructions
        )
        rule_status = result['rule_result'].get('run_status', 'Success')
        platform_status = result['platform_result'].get('run_status', 'Success')
        if rule_status == "Success" and platform_status == "Success":
            if attempt > 1:
                logging.info(f"Product {product} succeeded after {attempt} attempts.")
            return result
        logging.warning(f"Product {product} failed attempt {attempt} (rule: {rule_status}, platform: {platform_status})")
    logging.error(f"Product {product} failed after {max_retries} attempts.")
    # Mark run_status as Failed
    if 'run_status' not in result['rule_result']:
        result['rule_result']['run_status'] = 'Failed'
    if 'run_status' not in result['platform_result']:
        result['platform_result']['run_status'] = 'Failed'
    return result


def process_summary_with_retry(product, df_results, df_res_plt_results, latest_date,
                              model, summerizer_instructions, max_retries=3):
    """Retry summarization up to max_retries if run_status is Failed."""
    for attempt in range(1, max_retries + 1):
        summary = process_single_product_summary(
            product,
            df_results,
            df_res_plt_results,
            latest_date,
            model,
            summerizer_instructions
        )
        # Check if all summaries for this product succeeded
        all_success = all(
            s.get('run_status', 'Success') == 'Success'
            for s in summary
        )
        if all_success:
            if attempt > 1:
                logging.info(f"Summarization for product {product} succeeded after {attempt} attempts.")
            return summary
        logging.warning(f"Summarization for product {product} failed attempt {attempt}")
    logging.error(f"Summarization for product {product} failed after {max_retries} attempts.")
    # Mark run_status as Failed for all summaries
    for s in summary:
        s['run_status'] = 'Failed'
    return summary


# --- MAIN PIPELINE ---
def main(PROJECT_ID, END_DATE, REGION, MARKETPLACE):
    START_DATE = (pd.to_datetime(END_DATE) - timedelta(days=7)).date()
    START_DATE = pd.to_datetime(START_DATE).date()
    END_DATE = pd.to_datetime(END_DATE).date()
    logging.info(f"START: Pipeline for project={PROJECT_ID}, region={REGION}, dates={START_DATE} to {END_DATE}")

    ORG_TYPE = get_org_type(PROJECT_ID)
    # ORG_TYPE = 'Amazon_3P'
    BRAND = get_brand(PROJECT_ID)
    logging.info(f"Config: ORG_TYPE={ORG_TYPE}, BRAND={BRAND}")

    df_pap_bbx_final_7days, df_reseller = fetch_and_prepare_data(
        START_DATE, END_DATE, ORG_TYPE, BRAND, PROJECT_ID, REGION, MARKETPLACE
    )
    logging.info(f"Data loaded: {df_pap_bbx_final_7days.shape[0]} rows, {df_pap_bbx_final_7days.shape[1]} columns")

    model = Gemini(
        id=GEMINI_MODEL_ID,
        vertexai=True,
        project_id=GEMINI_PROJECT_ID,
        location=GEMINI_LOCATION
    )
    platform_instructions = load_prompt(PROMPT_DIR + (f'platform_{ORG_TYPE.lower()}.txt'))
    summerizer_instructions = load_prompt(PROMPT_DIR + (f'summarizer_{ORG_TYPE.lower()}.txt'))

    products = df_pap_bbx_final_7days['product_id'].unique()
#     products = ['B079J51NNB',
# 'B07F43RM55',
# 'B07R75XBR7',
# 'B0015R26V8',
# 'B09V1S3V12',
# 'B00JVOGSHA',
# 'B000GIQSVG',
# 'B000GIUROA',
# 'B000GIQT2O',
# 'B000GIPJY8',
# 'B000E8ZJGS']
    valid_cols = df_pap_bbx_final_7days.columns.tolist()
    latest_date = df_pap_bbx_final_7days['rounded_date'].max()
    logging.info(f"Processing {len(products)} products, latest_date={latest_date}")

    # Determine number of workers based on available CPU cores and product count
    max_workers = min(len(products), os.cpu_count() or 4, 8)  # Cap at 8 workers to avoid overwhelming the system
    logging.info(f"Using {max_workers} workers for parallel processing")
    logging.info(f"Thread details: products={len(products)}, cpu_cores={os.cpu_count()}, max_workers={max_workers}")

    # Phase 1: Parallel processing of rule-based and platform insights
    rule_based_results = []
    platform_results = []

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Submit all product processing tasks
        future_to_product = {
            executor.submit(
                process_with_retry,
                product,
                df_pap_bbx_final_7days,
                df_reseller,
                PROJECT_ID,
                REGION,
                valid_cols,
                latest_date,
                model,
                platform_instructions
            ): product for product in products
        }

        # Collect results as they complete
        for future in as_completed(future_to_product):
            product = future_to_product[future]
            try:
                result = future.result()
                rule_based_results.append(result['rule_result'])
                platform_results.append(result['platform_result'])
                logging.info(f"Completed processing for product: {product}")
            except Exception as e:
                logging.error(f"Error processing product {product}: {e}")
                # Add empty results to maintain order
                # rule_based_results.append({
                #     "product_id": product,
                #     "observations": f"Error processing product: {e}",
                #     "analysis_required": "No"
                # })
                # platform_results.append({
                #     'product_id': product,
                #     'platform_insights': f"Error processing product: {e}"
                # })
                raise

    df_results = pd.DataFrame(rule_based_results)
    df_res_plt_results = pd.DataFrame(platform_results)
    logging.info(f"Phase 1 complete: {len(rule_based_results)} rule-based, {len(platform_results)} platform insights")

    # Phase 2: Parallel processing of summarization
    summarizer_results = []

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Submit all summarization tasks
        future_to_product = {
            executor.submit(
                process_summary_with_retry,  # use the retry wrapper
                product,
                df_results,
                df_res_plt_results,
                latest_date,
                model,
                summerizer_instructions
            ): product for product in products
        }

        # Collect results as they complete
        for future in as_completed(future_to_product):
            product = future_to_product[future]
            try:
                summary = future.result()
                summarizer_results.extend(summary)
                logging.info(f"Completed summarization for product: {product}")
            except Exception as e:
                logging.error(f"Error summarizing product {product}: {e}")
                # Add empty summary to maintain order
                summarizer_results.extend([
                    {
                        'product_id': product,
                        'header': 'What happened yesterday',
                        'insight': f"Error summarizing product: {e}",
                        'input_tokens': 0,
                        'output_tokens': 0,
                        'total_tokens': 0,
                        'cost': 0,
                        'run_status': 'Failed'
                    },
                    {
                        'product_id': product,
                        'header': 'Reseller Impact',
                        'insight': f"Error summarizing product: {e}",
                        'input_tokens': 0,
                        'output_tokens': 0,
                        'total_tokens': 0,
                        'cost': 0,
                        'run_status': 'Failed'
                    },
                    {
                        'product_id': product,
                        'header': 'Cross Platform Dynamics',
                        'insight': f"Error summarizing product: {e}",
                        'input_tokens': 0,
                        'output_tokens': 0,
                        'total_tokens': 0,
                        'cost': 0,
                        'run_status': 'Failed'
                    }
                ])
                raise

    df_summarizer_results = pd.DataFrame(summarizer_results)
    logging.info(
        f"Phase 2 complete: {len(summarizer_results)} summarized insights ({len(summarizer_results) // 3} products)")

    out_filename = f"multi_v3_summarized_insights_{PROJECT_ID}_{ORG_TYPE}_{START_DATE}.csv"
    df_summarizer_results.to_csv(out_filename, index=False)
    # logging.info(f"Exported summarized insights to {out_filename}")

    write_llm_insights_to_bq(
        df_summarizer_results,
        ORG_TYPE,
        REGION,
        END_DATE,
        PROJECT_ID,
        MARKETPLACE
    )
    logging.info(f"BigQuery upload complete for {PROJECT_ID}")

    write_intermediate_insights_to_bq(
        df_results,
        df_res_plt_results,
        df_summarizer_results,
        ORG_TYPE,
        REGION,
        END_DATE,
        PROJECT_ID,
        MARKETPLACE
    )
    logging.info(f"BigQuery intermediate insights upload complete for {PROJECT_ID}")

    logging.info("Pipeline completed successfully")


# @functions_framework.http
# def hello_http(request):
#     request_json = request.get_json(silent=True)
#     request_args = request.args
#
#     # projectId
#     if request_json and 'projectId' in request_json:
#         project_id = request_json['projectId']
#     elif request_args and 'projectId' in request_args:
#         project_id = request_args['projectId']
#     else:
#         return 'Please Enter projectId (Eg: "i2o-preprod-su").'
#
#     # startDate
#     if request_json and 'startDate' in request_json:
#         start_date = request_json['startDate']
#     elif request_args and 'startDate' in request_args:
#         start_date = request_args['startDate']
#     else:
#         return 'Please Enter startDate.'
#
#     # startDate
#     if request_json and 'endDate' in request_json:
#         end_date = request_json['endDate']
#     elif request_args and 'endDate' in request_args:
#         end_date = request_args['endDate']
#     else:
#         return 'Please Enter endDate.'
#
#     # region (default: US)
#     if request_json and 'region' in request_json:
#         region = request_json['region']
#     elif request_args and 'region' in request_args:
#         region = request_args['region']
#     else:
#         region = "US"
#
#     # marketplace (default: Amazon)
#     if request_json and 'marketplace' in request_json:
#         marketplace = request_json['marketplace']
#     elif request_args and 'marketplace' in request_args:
#         marketplace = request_args['marketplace']
#     else:
#         marketplace = "Amazon"
#
#     try:
#         main(project_id, end_date, region, marketplace)
#         return f"Pipeline triggered for project_id={project_id}, period={end_date}, region={region}, marketplace={marketplace}"
#     except Exception as e:
#         logging.error(f"Pipeline failed: {e}")
#         return f"Pipeline failed: {e}", 500


if __name__ == '__main__':
    # PROJECT_ID = "i2o-dev-3p"
    # REGION = 'US'
    # END_DATE = "2025-08-06"
    # MARKETPLACE = "Amazon"
    PROJECT_ID = sys.argv[1]
    REGION = sys.argv[2]
    END_DATE = sys.argv[3]
    MARKETPLACE = sys.argv[4]
    jobId = sys.argv[5]
    detailId = sys.argv[6]
    print('PROJECT_ID',PROJECT_ID)
    print('REGION', REGION)
    print('END_DATE', END_DATE)
    print('MARKETPLACE', MARKETPLACE)
    print('jobId', jobId)
    print('detailId', detailId)
    start_time = time.time()

    main(PROJECT_ID, END_DATE, REGION, MARKETPLACE)

    end_time = time.time()
    elapsed_time = end_time - start_time


    print(f"\nTotal time taken: {elapsed_time:.2f} seconds")
