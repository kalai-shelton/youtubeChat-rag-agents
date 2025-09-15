import { Document } from "@langchain/core/documents";
import { OpenAIEmbeddings } from "@langchain/openai";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";
import { MemoryVectorStore } from "langchain/vectorstores/memory";

const embeddings = new OpenAIEmbeddings({
  model: "text-embedding-3-large",
});

export const vectorStore = new MemoryVectorStore(embeddings);

export const addYTVideoToVectorStore = async(videoData) => {
const{transcript,video_id}=videoData
  
  const docs = [
    new Document({
      pageContent: transcript,
      metadata: { video_id},
    }),
  ];

  const splitter = new RecursiveCharacterTextSplitter({
    chunkSize: 1000,
    chunkOverlap: 200,
  });

  const chunks = await splitter.splitDocuments(docs);

  //Embedding the chunks

  await vectorStore.addDocuments(chunks);
};
