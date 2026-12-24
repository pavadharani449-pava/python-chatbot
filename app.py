import re

import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Knowledge base: (question keywords, answer, example code)
KB = [
    (["python", "python programming language"],
     "Python is a simple, high-level programming language used for web, AI and data science.",
     'print("Hello, World!")'),
    (["variable", "declare variable"],
     "A variable is a name that stores a value.",
     'name = "Asha"\nage = 20'),
    (["data type", "datatype"],
     "Common data types are int, float, str, bool, list, tuple, set and dict.",
     'a = 10\nb = 2.5\nc = "hi"\nd = True'),
    (["list"],
     "A list is an ordered, changeable collection.",
     'fruits = ["apple", "mango"]\nfruits.append("banana")'),
    (["tuple"],
     "A tuple is an ordered collection that cannot be changed.",
     'point = (10, 20)'),
    (["difference list tuple", "list vs tuple"],
     "A list is changeable and uses [ ]. A tuple is not changeable and uses ( ).",
     'my_list = [1, 2]\nmy_tuple = (1, 2)'),
    (["dictionary", "dict"],
     "A dictionary stores data as key-value pairs.",
     'student = {"name": "Ravi", "mark": 90}\nprint(student["name"])'),
    (["set"],
     "A set is an unordered collection without duplicate values.",
     'numbers = {1, 2, 2, 3}\nprint(numbers)'),
    (["string"],
     "A string is a sequence of characters.",
     'text = "python"\nprint(text.upper())'),
    (["function", "def"],
     "A function is a reusable block of code, created using def.",
     'def add(a, b):\n    return a + b\n\nprint(add(2, 3))'),
    (["loop"],
     "Loops repeat code. Python has for loops and while loops.",
     'for i in range(3):\n    print(i)'),
    (["for loop"],
     "A for loop goes through each item in a sequence.",
     'for i in range(1, 6):\n    print(i)'),
    (["while loop"],
     "A while loop repeats as long as the condition is True.",
     'i = 1\nwhile i <= 5:\n    print(i)\n    i += 1'),
    (["if else", "condition", "elif"],
     "if, elif and else are used to make decisions.",
     'mark = 75\nif mark >= 50:\n    print("Pass")\nelse:\n    print("Fail")'),
    (["class"],
     "A class is a blueprint for creating objects.",
     'class Student:\n    def __init__(self, name):\n        self.name = name'),
    (["object"],
     "An object is an instance of a class.",
     'class Dog:\n    pass\n\nd = Dog()'),
    (["inheritance"],
     "Inheritance lets a child class use the features of a parent class.",
     'class Animal:\n    def eat(self):\n        print("Eating")\n\nclass Dog(Animal):\n    pass\n\nDog().eat()'),
    (["exception handling", "try except", "error handling"],
     "Exception handling uses try and except to manage errors.",
     'try:\n    print(10 / 0)\nexcept ZeroDivisionError:\n    print("Cannot divide by zero")'),
    (["file handling", "read file", "open file"],
     "Use open() to read or write files.",
     'with open("data.txt", "r") as f:\n    print(f.read())'),
    (["module", "import"],
     "A module is a Python file whose code you can import.",
     'import math\nprint(math.sqrt(16))'),
    (["lambda"],
     "A lambda is a small one-line function without a name.",
     'square = lambda x: x * x\nprint(square(4))'),
    (["input", "user input"],
     "input() reads text typed by the user.",
     'name = input("Enter your name: ")'),
    (["print", "print output"],
     "print() displays output on the screen.",
     'print("Hello")'),
]

# Words that do not help in matching
STOP = {"what", "is", "a", "an", "the", "how", "do", "i", "in", "explain", "define",
        "of", "to", "me", "can", "you", "tell", "about", "use", "does", "are", "and",
        "create", "write", "between", "please", "pls", "give", "example"}


# Clean the question (basic NLP)
def normalize(text):
    words = [w for w in re.findall(r"[a-z]+", text.lower()) if w not in STOP]
    if len(words) > 1:
        words = [w for w in words if w != "python"]
    return " ".join(w[:-1] if w.endswith("s") and len(w) > 3 else w for w in words)


phrases = [normalize(p) for item in KB for p in item[0]]
entries = [item for item in KB for _ in item[0]]
vectorizer = TfidfVectorizer(token_pattern=r"[a-z]+")
matrix = vectorizer.fit_transform(phrases)


# Find the closest question using cosine similarity
def get_answer(question):
    scores = cosine_similarity(vectorizer.transform([normalize(question)]), matrix)[0]
    best = scores.argmax()
    if scores[best] < 0.5:
        return "Sorry, I don't know that yet. Try asking about lists, loops or functions.", None
    return entries[best][1], entries[best][2]


st.title("Personal Python Chatbot")

if "history" not in st.session_state:
    st.session_state.history = []

question = st.chat_input("Ask a Python question")

if question:
    answer, code = get_answer(question)
    st.session_state.history.append((question, answer, code))

for q, a, c in st.session_state.history:
    with st.chat_message("user"):
        st.write(q)
    with st.chat_message("assistant"):
        st.write(a)
        if c:
            st.code(c, language="python")