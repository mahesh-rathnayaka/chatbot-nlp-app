from fastapi import FastAPI

from src.chatbot import chatbot_reply

app = FastAPI()


@app.get("/chat")
def chat(message: str):
    reply = chatbot_reply(message)
    return {"response": reply}


if __name__ == "__main__":
    print("Chatbot is running...")

    while True:
        user = input("You: ")

        if user.lower() == "quit":
            break

        reply = chatbot_reply(user)
        print("Bot:", reply)