import { ChatOpenAI, OpenAIEmbeddings } from "@langchain/openai";
import { createReactAgent } from "@langchain/langgraph/prebuilt";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";
import { Document } from "@langchain/core/documents";
import { tool } from "@langchain/core/tools";
import { z } from "zod";
import { MemoryVectorStore } from "langchain/vectorstores/memory";

import data from "./data.js";

const video1 = data[0];
const docs = [
  new Document({
    pageContent: video1.transcript,
    metadata: { video_id: video1.video_id },
  }),
];

const splitter = new RecursiveCharacterTextSplitter({
  chunkSize: 1000,
  chunkOverlap: 200,
});

const chunks = await splitter.splitDocuments(docs);

//Embedding the chunks

const embeddings = new OpenAIEmbeddings({
  model: "text-embedding-3-large",
});

const vectorStore = new MemoryVectorStore(embeddings);
await vectorStore.addDocuments(chunks);

//Retrieve the chunks
const retrievedDocs = await vectorStore.similaritySearch(
  "what was this video all about",
  1
);
//Tools
const retrievedTool = tool(
  async ({ query }) => {
    console.log("query",query)
    const retrievedDocs = await vectorStore.similaritySearch(query, 1);
    const serializedDocs = retrievedDocs.map((doc)=>doc.pageContent)

    return serializedDocs
  },
  {
    name: "retrieve",
    description:
      "Retrieve the most relevant chunks of text from the youtube video",
    schema: z.object({
      query: z.string(),
    }),
  }
);
const llm = new ChatOpenAI({
  modelName: "gpt-4o-mini",
  apiKey: process.env.OPENAI_API_KEY,
});

const agent = createReactAgent({ llm, tools: [retrievedTool] });

const results = await agent.invoke({
  messages: [{ role: "user", content: "What is he explaining about?" }],
});
console.log(results.messages.at(-1)?.content);
