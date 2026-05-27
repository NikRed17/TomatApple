import os
import requests
import telebot
from telebot import apihelper

BOT_TOKEN = "8308708451:AAFfskx4fcClotftZjJYGYYW6Z_GZ4ttSCc"

apihelper.CONNECT_TIMEOUT = 60
apihelper.READ_TIMEOUT = 60

bot = telebot.TeleBot(BOT_TOKEN)
API_URL = "http://127.0.0.1:8000/predict"

@bot.message_handler(commands=['start', 'help'])
def send_welcome(message):
    welcome_text = (
        f"Приветствуя, {message.from_user.first_name}.\n"
        "Я бот-классификатор изображений.\n\n"
        "Отправьте мне фотографию Яблока или Томата, и нейросеть определит класс объекта."
    )
    bot.reply_to(message, welcome_text)

def process_and_predict(file_id, message):
    local_filename = f"user_{message.chat.id}.jpg"
    try:
        bot.send_chat_action(message.chat.id, 'upload_photo')

        file_info = bot.get_file(file_id)
        downloaded_file = bot.download_file(file_info.file_path)

        with open(local_filename, 'wb') as new_file:
            new_file.write(downloaded_file)

        with open(local_filename, 'rb') as f:
            files = {'image': (local_filename, f, 'image/jpeg')}
            response = requests.post(API_URL, files=files, timeout=30)

        if response.status_code == 200:
            result = response.json()
            prediction = result.get("prediction", "Неизвестно")
            bot.reply_to(message, f"Результат модели: {prediction}")
        else:
            bot.reply_to(message, f"Ошибка соединения с API. Код: {response.status_code}")

    except requests.exceptions.Timeout:
        bot.reply_to(message, "Истекло время ожидания ответа от сервера классификации.")
    except Exception as e:
        bot.reply_to(message, f"Ошибка обработки запроса: {str(e)}")
    finally:
        if os.path.exists(local_filename):
            os.remove(local_filename)

@bot.message_handler(content_types=['photo'])
def handle_photo(message):
    file_id = message.photo[-1].file_id
    process_and_predict(file_id, message)

@bot.message_handler(content_types=['document'])
def handle_document(message):
    if message.document.mime_type and message.document.mime_type.startswith('image/'):
        file_id = message.document.file_id
        process_and_predict(file_id, message)
    else:
        bot.reply_to(message, "Ошибка: тип документа должен быть изображением.")

if __name__ == "__main__":
    print("Telegram-бот запущен.")
    bot.infinity_polling(timeout=90, long_polling_timeout=90)