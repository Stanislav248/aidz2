import re
from gensim.models import Word2Vec

corpus = [
    "The brown dog runs fast in the green park",
    "A small cat sleeps on the soft sofa all day",
    "The wild lion hunts in the tall grass",
    "The fast train travels from the city to the sea",
    "A red car stops at the traffic light in the city",
    "The big plane flies over the mountains and the sea",
    "She eats a fresh apple and drinks sweet tea",
    "The chef cooks tasty pasta with cheese and tomato",
    "We eat hot pizza and drink cold juice for dinner",
    "The young player kicks the ball into the goal",
    "The runner runs fast and wins the race",
    "The team plays football in the big stadium",
    "The new computer runs fast with a modern processor",
    "He writes code on the laptop and tests the program",
    "The smart phone connects to the internet and the cloud",
]

sentences = [re.findall(r"[a-z]+", s.lower()) for s in corpus]

model = Word2Vec(
    sentences=sentences,
    vector_size=50,
    window=3,
    min_count=1,
    sg=1,
    epochs=100,
    seed=42,
    workers=1,
)

vocab = model.wv.index_to_key
print(f"Кількість слів у словнику моделі: {len(vocab)}\n")

print("Усі слова словника:")
print(vocab, "\n")

for word in ["dog", "train", "pizza", "football", "computer"]:
    print(f"Вектор слова '{word}':")
    print(model.wv[word], "\n")
