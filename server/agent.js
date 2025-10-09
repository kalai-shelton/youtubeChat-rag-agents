import { ChatOpenAI, OpenAIEmbeddings } from "@langchain/openai";
import { createReactAgent } from "@langchain/langgraph/prebuilt";
import { tool } from "@langchain/core/tools";
import { z } from "zod";
import { MemorySaver } from "@langchain/langgraph";
import { vectorStore, addYTVideoToVectorStore } from "./embedings.js";
import data from "./data.js";


//Tools
const retrievedTool = tool(
  async ({ query }, { configurable: { video_id } }) => {
 
    const retrievedDocs = await vectorStore.similaritySearch(query, 3, 
    {video_id}
    );
    const serializedDocs = retrievedDocs.map((doc) => doc.pageContent);

    return serializedDocs;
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

const checkpointer = new MemorySaver();

export const agent = createReactAgent({ llm, tools: [retrievedTool], checkpointer });
const video_id = "okHkUIW46ks";
const results = await agent.invoke(
  {
    messages: [
      { role: "user", content: "What is the first step to start with python?" },
    ],
  },
  { configurable: { thread_id: 1, video_id } }
);
console.log(results.messages.at(-1)?.content);

