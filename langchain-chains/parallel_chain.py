from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.schema.runnable import RunnableParallel
from dotenv import load_dotenv

load_dotenv()

model1=ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite")

llm=HuggingFaceEndpoint(
    endpoint_url="google/gemma-2-2b-it",
    task='text-generation'
)
model2=ChatHuggingFace(llm=llm)


prompt1=PromptTemplate(
    template="generate a short and simple notes from the following text {text}",
    input_variables=['text']
)
prompt2=PromptTemplate(
    template="Generate 5 quetion and answers in the for of quiz with the following text \n {text}",
    input_variables=['text']
)
prompt3=PromptTemplate(
    template="Merge the provided notes and quiz into the follwoing into a single document {notes} \n {quiz}",
    input_variables=['notes', 'quiz']
)
parser=StrOutputParser()

parallel_chain=RunnableParallel({
    'notes':prompt1|model1|parser,
    'quiz':prompt2|model2|parser
})

merge_chain=prompt3|model2|parser
chain=parallel_chain|merge_chain
text="""
Python is a powerful object-oriented programming language that allows developers to organize code using classes and objects. 
Object-Oriented Programming (OOP) focuses on representing real-world entities as software objects that contain both data and behavior. 
A class in Python serves as a blueprint for creating objects, defining their attributes and methods. 
Attributes represent the properties or data of an object, while methods define the actions or behaviors that the object can perform. 
Objects are instances of classes, and each object can have its own unique data stored in attributes. 
Encapsulation is an important principle in OOP that restricts direct access to certain parts of an object to maintain data integrity. 
Python achieves encapsulation using access modifiers such as public, protected, and private attributes. 
Inheritance is another key concept that allows a class to derive properties and methods from another class, promoting code reusability. 
For example, a `Car` class can inherit from a `Vehicle` class, gaining all its features while adding new ones. 
Polymorphism allows different classes to implement methods with the same name but different behaviors, improving flexibility in code design. 
In Python, polymorphism is often achieved using method overriding, where a subclass redefines a method of its parent class. 
Abstraction is the process of hiding complex implementation details and showing only the necessary features of an object. 
It helps in reducing complexity and increasing the usability of code. 
Python supports abstraction through abstract classes and interfaces, typically implemented using the `abc` module. 
Together, these four main principles—encapsulation, inheritance, polymorphism, and abstraction—form the foundation of Python OOP. 
By using these principles, developers can design programs that are easier to understand, maintain, and scale. 
OOP also encourages modularity, meaning that each class or module can be developed and tested independently. 
In large-scale applications, OOP helps in organizing code into logical units, reducing duplication and improving collaboration. 
Overall, Object-Oriented Programming in Python makes it possible to write cleaner, more efficient, and reusable code. 
This approach has made Python one of the most popular languages for both beginners and experienced developers alike.

"""

result=chain.invoke({'text':text})
print(result)

chain.get_graph().print_ascii()