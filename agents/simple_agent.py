from rag.retrieval import retrieve
from rag.generation import rewrite_query, generate_answer

class SimpleAgent:
    def __init__(self):
        self.memory = []

    def run(self, query, docs, index):
        # Save user query
        self.memory.append(query)

        # Build contextual query using memory
        contextual_query = self.build_context(query)

        # Rewrite query
        rewritten_query = rewrite_query(contextual_query)

        # Retrieve
        retrieved = retrieve(rewritten_query, docs, index)

        if len(retrieved) == 0:
            return "I don't know based on the provided information.", []

        context = "\n".join(retrieved)

        # Generate answer
        answer = generate_answer(context, query)

        return answer, retrieved

    def build_context(self, query):
        """
        Simple memory-based context builder
        """

        if len(self.memory) < 2:
            return query

        # Use last 2 interactions for context
        history = "\n".join(self.memory[-2:])

        return f"""
        Previous conversation:
        {history}

        Current question:
        {query}
        """