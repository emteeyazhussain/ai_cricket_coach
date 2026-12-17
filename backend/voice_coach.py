import pyttsx3

engine = pyttsx3.init()

def speak_feedback(feedback_list):

    text = ". ".join(feedback_list)

    engine.say(text)

    engine.runAndWait()