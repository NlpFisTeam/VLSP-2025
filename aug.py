import asyncio
from openai import AsyncOpenAI
import json
from tqdm.asyncio import tqdm
from glob import glob
import math

client = AsyncOpenAI(
  base_url="https://openrouter.ai/api/v1",
  api_key="<key>",
)

Instruct = """
1.Generate header name for this paragraph in vietnamese, header name must be concise and have all information in that paragraph, all in vietnamese and do not make up
2. Summarize the paragraph in vietnamese, sumarize must be concise, keep main intent and content and have all information in that paragraph, all in vietnamese and do not make up
3. return in json format with two fields: "header" and "summary"

Paragraph:
"{paragraph}"

"""

async def process_item(item):
    """Process a single item asynchronously"""
    try:
        paragraph = item["content"]
        response = await client.chat.completions.create(
            model="qwen/qwen-2.5-7b-instruct",
            messages=[
                {"role": "user", "content": Instruct.format(paragraph=paragraph)}
            ],
            temperature=0.0,
        )
        content = response.choices[0].message.content
        item["augment"] = content
        return item
    except Exception as e:
        print(f"Error processing item: {e}")
        item["augment"] = ""
        return item

async def process_batch(batch, batch_id):
    """Process a batch of items asynchronously"""
    print(f"Starting batch {batch_id + 1}/10 with {len(batch)} items")
    
    # Use semaphore to limit concurrent requests within each batch
    semaphore = asyncio.Semaphore(5)  # Limit to 5 concurrent requests per batch
    
    async def process_with_semaphore(item):
        async with semaphore:
            return await process_item(item)
    
    tasks = [process_with_semaphore(item) for item in batch]
    results = []
    
    # Process with progress bar for this batch
    for coro in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc=f"Batch {batch_id + 1}"):
        result = await coro
        results.append(result)
    
    print(f"Completed batch {batch_id + 1}/10")
    return results

def split_into_batches(data, num_batches=10):
    """Split data into specified number of batches"""
    batch_size = math.ceil(len(data) / num_batches)
    batches = []
    for i in range(0, len(data), batch_size):
        batches.append(data[i:i + batch_size])
    return batches

async def main():
    file = "./data/legal_corpus.json"
    
    print("Loading data...")
    with open(file, 'r', encoding='utf-8') as f:
        data_corpus = json.load(f)
    data = []
    for doc in data_corpus:
        list_articles = doc.get("content")
        for article in list_articles:
            if article.get("content_Article") is not None:
                aid = article.get("aid")
                law_id = doc.get("law_id")
                content = article.get("content_Article")
                data.append({
                    "aid": aid,
                    "law_id": law_id,
                    "content": content
                })
    
    print(f"Total items to process: {len(data)}")
    
    # Split data into 10 batches
    batches = split_into_batches(data, 20)
    print(f"Split into {len(batches)} batches")
    
    # Process all batches concurrently
    print("Starting async processing...")
    batch_tasks = [process_batch(batch, i) for i, batch in enumerate(batches)]
    batch_results = await asyncio.gather(*batch_tasks)
    
    # Flatten results and maintain original order
    new_chunks = []
    for batch_result in batch_results:
        new_chunks.extend(batch_result)
    
    # Save results
    augment_file = f"/home/ubuntu/hoailb3/Master/vlsp/aug_chunks/{file.split('/')[-1]}"
    print(f"Saving results to {augment_file}")
    with open(augment_file, "w", encoding='utf-8') as f:
        json.dump(new_chunks, f, ensure_ascii=False, indent=4)
    
    print(f"Processing complete! Processed {len(new_chunks)} items")

if __name__ == "__main__":
    asyncio.run(main())


