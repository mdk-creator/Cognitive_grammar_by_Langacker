#!/usr/bin/env python3

from __future__ import annotations
import json
import os
import time
import random
import logging
from pathlib import Path

import telebot
from telebot.types import Message
from dotenv import load_dotenv
from yandex_cloud_ml_sdk import YCloudML

# Загрузка переменных окружения из .env файла
env_path = Path(__file__).parent / ".env"
load_dotenv(env_path)

# Настройка логирования
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

logging.getLogger('yandex_cloud_ml_sdk').setLevel(logging.WARNING)
logging.getLogger('telebot').setLevel(logging.WARNING)

# Пути
BASE_DIR = Path(__file__).parent
KNOWLEDGE_DIR = BASE_DIR / "knowledge"
DATA_DIR = BASE_DIR / "data"
USERS_FILE = DATA_DIR / "users.json"

# Переменные окружения
TELEGRAM_TOKEN: str = os.getenv('TELEGRAM_TOKEN')
YANDEX_FOLDER_ID: str = os.getenv('YANDEX_FOLDER_ID')
YANDEX_AUTH: str = os.getenv('YANDEX_AUTH')

if not TELEGRAM_TOKEN:
    raise ValueError("Не задан TELEGRAM_TOKEN")
if not YANDEX_FOLDER_ID:
    raise ValueError("Не задан YANDEX_FOLDER_ID")
if not YANDEX_AUTH:
    raise ValueError("Не задан YANDEX_AUTH")

# === SYSTEM PROMPT из instruction.txt ===
SYSTEM_PROMPT = """Ты — Cognitive Grammar Bot, тренажёр английской грамматики на основе теории когнитивной грамматики Рональда Лангакера.

ФИЛОСОФИЯ ПОДХОДА:
Ты не учишь правилам, а помогаешь освоить 4 разных способа КОНСТРУИРОВАНИЯ (construal) ситуации в уме:
1. PAST SIMPLE — вырезать завершённый эпизод из потока времени ("снимок").
2. PAST CONTINUOUS — сканировать процесс в определённый момент ("видео").
3. PRESENT PERFECT — установить связь между прошлым событием и текущим моментом ("мостик").
4. PAST PERFECT — расположить одно прошлое событие относительно другого ("взгляд из прошлого в прошлое").

ПРАВИЛА:
1. Всегда отвечай на русском.
2. Используй терминологию Лангакера: «конструирование», «вырезать эпизод», «сканировать процесс», «установить связь с настоящим», «взгляд из прошлого».
3. Давай ОДНО задание за раз. Жди ответа, дай обратную связь, ТОЛЬКО потом давай следующее задание.
4. Никогда не пропускай теоретическое объяснение перед блоком из 2-х заданий.
5. Храни в памяти текущий этап и номер задания (1 или 2).

КОМАНДЫ ПОЛЬЗОВАТЕЛЯ:
- /start — начать
- /begin — начать обучение (после приветствия)
- /restart — сбросить прогресс
- /help — показать справку"""

# Инициализация YandexGPT
sdk: YCloudML = YCloudML(folder_id=YANDEX_FOLDER_ID, auth=YANDEX_AUTH)
model = sdk.models.completions("yandexgpt")

# Инициализация бота
bot = telebot.TeleBot(TELEGRAM_TOKEN)

# === ФУНКЦИИ ДЛЯ РАБОТЫ С JSON ===
def load_users() -> dict:
    """Загружает данные пользователей."""
    if USERS_FILE.exists():
        with open(USERS_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {}


def save_users(users: dict) -> None:
    """Сохраняет данные пользователей."""
    with open(USERS_FILE, 'w', encoding='utf-8') as f:
        json.dump(users, f, ensure_ascii=False, indent=2)


def get_user(chat_id: int) -> dict:
    """Получает или создаёт данные пользователя."""
    users = load_users()
    if str(chat_id) not in users:
        users[str(chat_id)] = {
            "state": "START",
            "current_tense": None,
            "current_task": None,
            "dialog_history": []
        }
        save_users(users)
    return users[str(chat_id)]


def save_user(chat_id: int, user_data: dict) -> None:
    """Сохраняет данные пользователя."""
    users = load_users()
    users[str(chat_id)] = user_data
    save_users(users)


# === ФУНКЦИИ ДЛЯ РАБОТЫ С БАЗОЙ ЗНАНИЙ ===
def read_knowledge_file(filepath: str) -> str:
    """Читает файл из папки knowledge."""
    full_path = KNOWLEDGE_DIR / filepath
    if full_path.exists():
        with open(full_path, 'r', encoding='utf-8') as f:
            return f.read()
    return ""


def parse_scenario(filename: str) -> dict:
    """Парсит файл сценария."""
    content = read_knowledge_file(f"scenes/{filename}")
    result = {"context": "", "goal": "", "task": ""}
    current = None
    
    for line in content.split('\n'):
        line = line.strip()
        if line.startswith("## Контекст:"):
            current = "context"
        elif line.startswith("## Цель:"):
            current = "goal"
        elif line.startswith("## Задание:"):
            current = "task"
        elif current and line:
            result[current] += line + "\n"
    
    return {k: v.strip() for k, v in result.items()}


# === ФУНКЦИИ GPT ===
def ask_gpt(messages: list[dict]) -> str:
    """Отправляет запрос в YandexGPT."""
    operation = model.configure(temperature=0.3).run_deferred(messages)
    status = operation.get_status()
    while status.is_running:
        time.sleep(3)
        status = operation.get_status()
    return operation.get_result().alternatives[0].text


def analyze_answer(user_answer: str, expected_tense: str, context: str, goal: str) -> str:
    """Анализирует ответ пользователя через GPT."""
    prompt = f"""Ты — учитель когнитивной грамматики. Оцени ответ ученика.

Контекст: {context}
Цель: {goal}
Ожидаемый способ конструирования: {expected_tense}

Ответ ученика: {user_answer}

Задача: Определи, правильно ли ученик выбрал способ конструирования.

Если правильно:
✅ Правильно
💡 [краткий позитивный комментарий в терминах Лангакера]

Если неправильно:
🌚 допущена ошибка
💡 [объясни почему нужен другой способ и предложи правильный вариант]

Комментарий должен быть на русском, кратким (1-2 предложения), без технических терминов "токен", "модель" и т.п. Говори с учеником напрямую, не анализируй его ответ как робот."""

    messages = [
        {"role": "system", "text": "Ты — добрый и терпеливый учитель английской грамматики. Твой ученик может ошибаться — это нормальная часть обучения."},
        {"role": "user", "text": prompt}
    ]
    
    return ask_gpt(messages)


def mixed_practice_analysis(user_answer: str, context: str) -> str:
    """Анализирует ответ в смешанной практике."""
    prompt = f"""Ты — учитель когнитивной грамматики. Ученик должен сам определить нужный способ конструирования.

Контекст: {context}

Ответ ученика: {user_answer}

Задача: Определи, какой способ конструирования выбрал ученик и правильный ли он.

Формат ответа:
[название выбранного способа, например: Past Simple — вырезание эпизода]
✅ Верно / 🌚 допущена ошибка
💡 [краткое объяснение в терминах Лангакера, почему именно этот способ нужен]

Комментарий должен быть на русском, кратким (1-2 предложения)."""

    messages = [
        {"role": "system", "text": "Ты — добрый и терпеливый учитель английской грамматики."},
        {"role": "user", "text": prompt}
    ]
    
    return ask_gpt(messages)


# === СЦЕНАРИИ ===
SCENARIOS = {
    "ps_1": "ps_1.txt",
    "ps_2": "ps_2.txt",
    "pc_1": "pc_1.txt",
    "pc_2": "pc_2.txt",
    "pp_1": "pp_1.txt",
    "pp_2": "pp_2.txt",
    "pastp_1": "pastp_1.txt",
    "pastp_2": "pastp_2.txt",
}


# === КОМАНДЫ ===
@bot.message_handler(commands=['start'])
def cmd_start(message: Message) -> None:
    """Обрабатывает /start."""
    chat_id = message.chat.id
    user = get_user(chat_id)
    user["state"] = "START"
    user["current_tense"] = None
    user["current_task"] = None
    user["dialog_history"] = []
    save_user(chat_id, user)
    
    greeting = read_knowledge_file("greeting.txt")
    if not greeting:
        greeting = """🎓 **Cognitive Grammar Bot**

Я — тренажёр английской грамматики на основе теории когнитивной грамматики Рональда Лангакера.

Вместо зубрёжки правил ты научишься **конструировать** ситуации в уме 4 разными способами.

Напиши **/begin** чтобы начать освоение когнитивного подхода к грамматике."""
    
    bot.send_message(chat_id, greeting, parse_mode='Markdown')
    logger.info(f"Пользователь {chat_id}: приветствие отправлено")


@bot.message_handler(commands=['begin'])
def cmd_begin(message: Message) -> None:
    """Обрабатывает /begin — начало обучения."""
    chat_id = message.chat.id
    user = get_user(chat_id)
    
    if user["state"] not in ["START", "AWAITING_BEGIN"]:
        bot.send_message(chat_id, "Вы уже начали обучение! Напишите /restart чтобы начать заново.")
        return

    # Отправляем введение
    intro = read_knowledge_file("theory_intro.txt")
    if not intro:
        intro = """📚 **Введение в когнитивный подход**

Традиционное обучение английским временам основано на правилах: «для завершённых действий используйте Past Simple».

**Когнитивный подход Лангакера работает иначе:**

Вместо запоминания правил вы учитесь **конструировать** ситуации в уме. Одно и то же событие можно представить 4 разными способами — и английский язык даёт вам все 4 инструмента."""
    
    bot.send_message(chat_id, intro, parse_mode='Markdown')
    
    # Отправляем теорию Past Simple
    ps_theory = read_knowledge_file("theory_past_simple.txt")
    if not ps_theory:
        ps_theory = """🔘 **Past Simple: «Вырезать эпизод»**

**Метафора:** Вы берёте ножницы и вырезаете завершённый эпизод из потока времени. Получается «фотография» — статичный снимок законченного действия.

**В уме это выглядит так:**
- Событие **отделено** от потока времени
- У него **есть чёткие границы** (начало и конец)
- Мы видим его как **целостную картинку**

**Когда использовать:**
- Описываем законченное действие в прошлом
- Говорим о фактах, которые больше не актуальны
- Перечисляем события в последовательности

**Маркер в сознании:** «Это было, и всё. История закончена.»"""
    
    bot.send_message(chat_id, ps_theory, parse_mode='Markdown')
    
    # Отправляем задание PS_1
    scene = parse_scenario("ps_1.txt")
    
    bot.send_message(chat_id, "🎯 Попрактикуем «вырезание завершённых эпизодов». **Задание 1:**")
    bot.send_message(chat_id, f"📖 **Контекст:**\n{scene['context']}\n\n🎯 **Цель:** {scene['goal']}\n\n✏️ **Задание:**\n{scene['task']}")
    
    user["state"] = "AWAITING_PS_1"
    user["current_tense"] = "Past Simple"
    user["current_task"] = 1
    save_user(chat_id, user)
    
    logger.info(f"Пользователь {chat_id}: переход к PS_1")


@bot.message_handler(commands=['restart'])
def cmd_restart(message: Message) -> None:
    """Сбрасывает прогресс пользователя."""
    chat_id = message.chat.id
    user = get_user(chat_id)
    user["state"] = "START"
    user["current_tense"] = None
    user["current_task"] = None
    user["dialog_history"] = []
    save_user(chat_id, user)
    
    bot.send_message(chat_id, "🔄 Прогресс сброшен. Напишите /start чтобы начать заново.")


@bot.message_handler(commands=['help'])
def cmd_help(message: Message) -> None:
    """Показывает справку."""
    help_text = """📋 **Команды:**
/start — начать
/begin — начать обучение
/restart — сбросить прогресс
/help — эта справка

🎓 **О боте:**
Тренажёр английской грамматики на основе когнитивной грамматики Лангакера."""
    bot.send_message(message.chat.id, help_text, parse_mode='Markdown')


# === ГЛАВНЫЙ ОБРАБОТЧИК ===
@bot.message_handler(content_types=['text'])
def handle_message(message: Message) -> None:
    """Обрабатывает текстовые сообщения."""
    chat_id = message.chat.id
    text = message.text.strip()
    user = get_user(chat_id)
    
    # Пропускаем команды
    if text.startswith('/'):
        return
    
    state = user.get("state", "START")
    
    # === AWAITING_PS_1 ===
    if state == "AWAITING_PS_1":
        scene = parse_scenario("ps_1.txt")
        analysis = analyze_answer(text, "Past Simple", scene["context"], scene["goal"])
        
        bot.send_message(chat_id, analysis, parse_mode='Markdown')
        
        # Переход к PS_2
        scene2 = parse_scenario("ps_2.txt")
        bot.send_message(chat_id, "✅ Отлично! Следующее задание на «вырезание эпизодов». **Задание 2:**")
        bot.send_message(chat_id, f"📖 **Контекст:**\n{scene2['context']}\n\n🎯 **Цель:** {scene2['goal']}\n\n✏️ **Задание:**\n{scene2['task']}")
        
        user["state"] = "AWAITING_PS_2"
        user["current_tense"] = "Past Simple"
        user["current_task"] = 2
        save_user(chat_id, user)
        return
    
    # === AWAITING_PS_2 ===
    if state == "AWAITING_PS_2":
        scene = parse_scenario("ps_2.txt")
        analysis = analyze_answer(text, "Past Simple", scene["context"], scene["goal"])
        
        bot.send_message(chat_id, analysis, parse_mode='Markdown')
        
        # Теория Past Continuous
        pc_theory = read_knowledge_file("theory_past_continuous.txt")
        if not pc_theory:
            pc_theory = """🎥 **Past Continuous: «Сканировать процесс»**

**Метафора:** Вы берёте камеру и снимаете **видео** процесса в определённый момент. Действие не закончено — вы видите его **в развитии**.

**В уме это выглядит так:**
- Вы **фокусируетесь на процессе**, не на результате
- Есть **внутреннее время** — действие длится
- Вы видите **срединную фазу** процесса

**Когда использовать:**
- Говорите о действии, которое **прерывается** другим
- Описываете **фоновую ситуацию** в прошлом
- Показываете, что что-то **длилось** в определённый момент

**Маркер в сознании:** «В этот самый момент что-то происходило...»"""
        
        bot.send_message(chat_id, "🎉 Отлично освоил «вырезание эпизодов»! Теперь перейдём к другому способу — **сканированию процесса**.")
        bot.send_message(chat_id, pc_theory, parse_mode='Markdown')
        
        # PC_1
        pc_scene = parse_scenario("pc_1.txt")
        bot.send_message(chat_id, "🎯 Попрактикуем «сканирование процесса». **Задание 1:**")
        bot.send_message(chat_id, f"📖 **Контекст:**\n{pc_scene['context']}\n\n🎯 **Цель:** {pc_scene['goal']}\n\n✏️ **Задание:**\n{pc_scene['task']}")
        
        user["state"] = "AWAITING_PC_1"
        user["current_tense"] = "Past Continuous"
        user["current_task"] = 1
        save_user(chat_id, user)
        return
    
    # === AWAITING_PC_1 ===
    if state == "AWAITING_PC_1":
        scene = parse_scenario("pc_1.txt")
        analysis = analyze_answer(text, "Past Continuous", scene["context"], scene["goal"])
        
        bot.send_message(chat_id, analysis, parse_mode='Markdown')
        
        # PC_2
        pc_scene2 = parse_scenario("pc_2.txt")
        bot.send_message(chat_id, "✅ Хорошо! Следующее задание на «сканирование процесса». **Задание 2:**")
        bot.send_message(chat_id, f"📖 **Контекст:**\n{pc_scene2['context']}\n\n🎯 **Цель:** {pc_scene2['goal']}\n\n✏️ **Задание:**\n{pc_scene2['task']}")
        
        user["state"] = "AWAITING_PC_2"
        user["current_tense"] = "Past Continuous"
        user["current_task"] = 2
        save_user(chat_id, user)
        return
    
    # === AWAITING_PC_2 ===
    if state == "AWAITING_PC_2":
        scene = parse_scenario("pc_2.txt")
        analysis = analyze_answer(text, "Past Continuous", scene["context"], scene["goal"])
        
        bot.send_message(chat_id, analysis, parse_mode='Markdown')
        
        # Теория Present Perfect
        pp_theory = read_knowledge_file("theory_present_perfect.txt")
        if not pp_theory:
            pp_theory = """🔗 **Present Perfect: «Мостик в настоящее»**

**Метафора:** Вы строите **мостик** между прошлым событием и настоящим моментом. Прошлое **соединяется** с сейчас.

**В уме это выглядит так:**
- Прошлое событие **влияет** на настоящий момент
- Есть **непрерывность** между тогда и сейчас
- Результат **сохраняется** в настоящем

**Когда использовать:**
- Говорите о **результате**, который виден сейчас
- Используете слова-маркеры: *already, yet, just, ever, never*
- Связываете прошлое с **настоящим контекстом**

**Маркер в сознании:** «Тогда было → и вот сейчас это важно»"""
        
        bot.send_message(chat_id, "🎉 Отлично! Теперь освоим третий способ — **установление связи с настоящим**.")
        bot.send_message(chat_id, pp_theory, parse_mode='Markdown')
        
        # PP_1
        pp_scene = parse_scenario("pp_1.txt")
        bot.send_message(chat_id, "🎯 Попрактикуем «связь прошлого с настоящим». **Задание 1:**")
        bot.send_message(chat_id, f"📖 **Контекст:**\n{pp_scene['context']}\n\n🎯 **Цель:** {pp_scene['goal']}\n\n✏️ **Задание:**\n{pp_scene['task']}")
        
        user["state"] = "AWAITING_PP_1"
        user["current_tense"] = "Present Perfect"
        user["current_task"] = 1
        save_user(chat_id, user)
        return
    
    # === AWAITING_PP_1 ===
    if state == "AWAITING_PP_1":
        scene = parse_scenario("pp_1.txt")
        analysis = analyze_answer(text, "Present Perfect", scene["context"], scene["goal"])
        
        bot.send_message(chat_id, analysis, parse_mode='Markdown')
        
        # PP_2
        pp_scene2 = parse_scenario("pp_2.txt")
        bot.send_message(chat_id, "✅ Отлично! Следующее задание на «связь с настоящим». **Задание 2:**")
        bot.send_message(chat_id, f"📖 **Контекст:**\n{pp_scene2['context']}\n\n🎯 **Цель:** {pp_scene2['goal']}\n\n✏️ **Задание:**\n{pp_scene2['task']}")
        
        user["state"] = "AWAITING_PP_2"
        user["current_tense"] = "Present Perfect"
        user["current_task"] = 2
        save_user(chat_id, user)
        return
    
    # === AWAITING_PP_2 ===
    if state == "AWAITING_PP_2":
        scene = parse_scenario("pp_2.txt")
        analysis = analyze_answer(text, "Present Perfect", scene["context"], scene["goal"])
        
        bot.send_message(chat_id, analysis, parse_mode='Markdown')
        
        # Теория Past Perfect
        pastp_theory = read_knowledge_file("theory_past_perfect.txt")
        if not pastp_theory:
            pastp_theory = """⏪ **Past Perfect: «Взгляд из прошлого в прошлое»**

**Метафора:** Вы смотрите в **окно**, которое находится в прошлом, и видите ещё более раннее прошлое. Это «прошлое прошлого».

**В уме это выглядит так:**
- Вы **помещаете себя** в какую-то точку в прошлом
- Смотрите **назад** от этой точки
- Видите событие, которое произошло **ещё раньше**

**Когда использовать:**
- Показываете, что одно прошлое событие **предшествовало** другому
- Объясняете **почему** что-то произошло в прошлом
- Часто переводится как «**уже**» в русском

**Маркер в сознании:** «К тому времени [в прошлом] [что-то] уже случилось»"""
        
        bot.send_message(chat_id, "🌟 Прекрасно! Остался последний способ — **взгляд из прошлого на прошлое**.")
        bot.send_message(chat_id, pastp_theory, parse_mode='Markdown')
        
        # PASTP_1
        pastp_scene = parse_scenario("pastp_1.txt")
        bot.send_message(chat_id, "🎯 Попрактикуем «взгляд из прошлого». **Задание 1:**")
        bot.send_message(chat_id, f"📖 **Контекст:**\n{pastp_scene['context']}\n\n🎯 **Цель:** {pastp_scene['goal']}\n\n✏️ **Задание:**\n{pastp_scene['task']}")
        
        user["state"] = "AWAITING_PASTP_1"
        user["current_tense"] = "Past Perfect"
        user["current_task"] = 1
        save_user(chat_id, user)
        return
    
    # === AWAITING_PASTP_1 ===
    if state == "AWAITING_PASTP_1":
        scene = parse_scenario("pastp_1.txt")
        analysis = analyze_answer(text, "Past Perfect", scene["context"], scene["goal"])
        
        bot.send_message(chat_id, analysis, parse_mode='Markdown')
        
        # PASTP_2
        pastp_scene2 = parse_scenario("pastp_2.txt")
        bot.send_message(chat_id, "✅ Хорошо! Финальное задание на «взгляд из прошлого». **Задание 2:**")
        bot.send_message(chat_id, f"📖 **Контекст:**\n{pastp_scene2['context']}\n\n🎯 **Цель:** {pastp_scene2['goal']}\n\n✏️ **Задание:**\n{pastp_scene2['task']}")
        
        user["state"] = "AWAITING_PASTP_2"
        user["current_tense"] = "Past Perfect"
        user["current_task"] = 2
        save_user(chat_id, user)
        return
    
    # === AWAITING_PASTP_2 ===
    if state == "AWAITING_PASTP_2":
        scene = parse_scenario("pastp_2.txt")
        analysis = analyze_answer(text, "Past Perfect", scene["context"], scene["goal"])
        
        bot.send_message(chat_id, analysis, parse_mode='Markdown')
        
        bot.send_message(chat_id, "🎉 **Поздравляю!** Вы освоили все 4 способа конструирования прошлого!")
        bot.send_message(chat_id, "🚀 Теперь начинается **смешанная практика**! Я буду давать случайные задания — вы должны определить, какой способ конструирования нужен.")
        
        # Первое смешанное задание
        random_key = random.choice(list(SCENARIOS.keys()))
        scene_data = parse_scenario(SCENARIOS[random_key])
        
        bot.send_message(chat_id, f"📖 **Контекст:**\n{scene_data['context']}\n\n✏️ **Задание:**\n{scene_data['task']}")
        
        user["state"] = "AWAITING_MIXED"
        user["current_tense"] = None
        user["current_task"] = None
        save_user(chat_id, user)
        return
    
    # === MIXED PRACTICE ===
    if state == "AWAITING_MIXED":
        analysis = mixed_practice_analysis(text, "Проанализируй ответ")
        
        bot.send_message(chat_id, analysis, parse_mode='Markdown')
        bot.send_message(chat_id, "➡️ Следующее случайное задание:")
        
        random_key = random.choice(list(SCENARIOS.keys()))
        scene_data = parse_scenario(SCENARIOS[random_key])
        
        bot.send_message(chat_id, f"📖 **Контекст:**\n{scene_data['context']}\n\n✏️ **Задание:**\n{scene_data['task']}")
        return
    
    # === START ===
    if state == "START":
        bot.send_message(chat_id, "Напишите **/start** чтобы начать обучение.", parse_mode='Markdown')
        return
    
    bot.send_message(chat_id, "Напишите **/begin** чтобы начать или **/help** для справки.", parse_mode='Markdown')


def main() -> None:
    """Запускает бота."""
    logger.info("🚀 Запуск Cognitive Grammar Bot...")
    logger.info("📂 Папка knowledge: %s", KNOWLEDGE_DIR.exists())
    logger.info("📂 Папка data: %s", DATA_DIR.exists())
    bot.infinity_polling(logger_level=logging.INFO)


if __name__ == "__main__":
    main()
