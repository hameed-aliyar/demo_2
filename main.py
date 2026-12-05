from langchain.chat_models import init_chat_model
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableSequence, RunnableParallel, RunnablePassthrough, RunnableLambda, RunnableBranch
from dotenv import load_dotenv

load_dotenv()

prompt_genarate = PromptTemplate(
    template="Give me a detailed explanation on topic: {topic}",
    input_variables=["topic"]
)

prompt_summarise = PromptTemplate(
    template="Summarise the Explanation: {explanation} in a single sentence",
    input_variables=["explanation"]
)

# prompt1 = PromptTemplate(
#     template="Give me a joke on topic: {topic}",
#     input_variables=["topic"]
# )

# prompt2 = PromptTemplate(
#     template="Explain the joke: {joke}",
#     input_variables=["joke"]
# )

model = init_chat_model(model="groq:openai/gpt-oss-120b")

parser = StrOutputParser()

generate_description_chain = RunnableSequence(prompt_genarate, model, parser)  # prompt | model | parser


# explain_joke_chain = RunnableSequence(prompt2, model, parser)

summarise_chain = RunnableSequence(prompt_summarise, model, parser)


branching_chain = RunnableBranch(
    (lambda x: len(x.split()) > 500, summarise_chain),
    RunnablePassthrough()
)

final_chain = RunnableSequence(generate_description_chain, branching_chain)

response = final_chain.invoke({"topic": "AI"})


print(response)