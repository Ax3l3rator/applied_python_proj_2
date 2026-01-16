from __future__ import annotations
import numpy as np
import cv2
from io import BytesIO
from pyzbar.pyzbar import decode as zbar_decode
import asyncio
import json
import logging
import os
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import aiohttp
from aiogram import Bot, Dispatcher, F
from aiogram.filters import Command, CommandObject
from aiogram.fsm.context import FSMContext
from aiogram.fsm.state import State, StatesGroup
from aiogram.types import Message


BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY", "").strip()

DATA_PATH = Path(os.getenv("DATA_PATH", "data.json"))


class JsonStorage:
    def __init__(self, path: Path):
        self.path = path
        self._lock = asyncio.Lock()

    async def _read(self) -> dict[str, Any]:
        if not self.path.exists():
            return {"users": {}}
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            return {"users": {}}

    async def _write(self, data: dict[str, Any]) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    async def get_user(self, user_id: int) -> dict[str, Any]:
        async with self._lock:
            data = await self._read()
            return data["users"].get(str(user_id), {"profile": None, "daily": {}})

    async def upsert_profile(self, user_id: int, profile: dict[str, Any]) -> None:
        async with self._lock:
            data = await self._read()
            users = data.setdefault("users", {})
            user = users.setdefault(str(user_id), {"profile": None, "daily": {}})
            user["profile"] = profile
            await self._write(data)

    async def get_daily(self, user_id: int, day: str) -> dict[str, Any]:
        async with self._lock:
            data = await self._read()
            users = data.setdefault("users", {})
            user = users.setdefault(str(user_id), {"profile": None, "daily": {}})
            daily = user.setdefault("daily", {})
            return daily.setdefault(day, {"water_ml": 0, "food_kcal": 0.0, "burned_kcal": 0.0})

    async def update_daily(self, user_id: int, day: str, patch: dict[str, Any]) -> dict[str, Any]:
        async with self._lock:
            data = await self._read()
            users = data.setdefault("users", {})
            user = users.setdefault(str(user_id), {"profile": None, "daily": {}})
            daily = user.setdefault("daily", {})
            row = daily.setdefault(day, {"water_ml": 0, "food_kcal": 0.0, "burned_kcal": 0.0})
            for k, v in patch.items():
                row[k] = v
            await self._write(data)
            return row

    async def reset_day(self, user_id: int, day: str) -> None:
        async with self._lock:
            data = await self._read()
            users = data.setdefault("users", {})
            user = users.setdefault(str(user_id), {"profile": None, "daily": {}})
            daily = user.setdefault("daily", {})
            daily[day] = {"water_ml": 0, "food_kcal": 0.0, "burned_kcal": 0.0}
            await self._write(data)


@dataclass
class Profile:
    weight_kg: float
    height_cm: float
    age_years: int
    activity_min_per_day: int
    city: str
    sex: str = "unspecified"
    water_goal_ml: int = 0
    calorie_goal_kcal: int = 0


def _round_int(x: float) -> int:
    return int(round(x))


def calc_water_goal_ml(weight_kg: float, activity_min_per_day: int, temp_c: Optional[float]) -> int:
    base = weight_kg * 30.0
    activity_add = (activity_min_per_day // 30) * 500.0
    hot_add = 0.0
    if temp_c is not None and temp_c > 25.0:
        hot_add = 1000.0 if temp_c > 30.0 else 500.0
    return _round_int(base + activity_add + hot_add)


def calc_calorie_goal_kcal(weight_kg: float, height_cm: float, age_years: int, sex: str, activity_min_per_day: int) -> int:
    # base (близко к Mifflin-St Jeor ИМТ)
    sex_adj = 0.0
    if sex == "male":
        sex_adj = 5.0
    elif sex == "female":
        sex_adj = -161.0
    base = 10.0 * weight_kg + 6.25 * height_cm - 5.0 * age_years + sex_adj

    activity_add = min(400.0, (activity_min_per_day // 30) * 100.0)
    return max(1200, _round_int(base + activity_add))


def kcal_burned_by_workout(weight_kg: float, minutes: int, workout_type: str) -> float:

    # kcal = MET * weight(kg) * hrs
    # https://pacompendium.com/adult-compendium/
    wt = workout_type.lower().strip()
    met_map = {
        "ходьба": 3.5,
        "walking": 3.5,
        "бег": 7.5,
        "running": 7.5,
        "велосипед": 5.8,
        "cycling": 5.8,
        "плавание": 5.8,
        "swimming": 5.8,
        "йога": 3.0,
        "yoga": 3.0,
        "силовая": 5.0,
        "strength": 5.0,
    }
    met = met_map.get(wt, 7.0)
    return met * weight_kg * (minutes / 60)


async def fetch_current_temp_c(city: str) -> Optional[float]:
    if not OPENWEATHER_API_KEY:
        return None

    url = "https://api.openweathermap.org/data/2.5/weather"
    params = {"q": city, "appid": OPENWEATHER_API_KEY, "units": "metric"}

    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(url, params=params, timeout=aiohttp.ClientTimeout(total=10)) as r:
                if r.status != 200:
                    return None
                data = await r.json()
                main = data.get("main", {})
                temp = main.get("temp", None)
                return float(temp) if temp is not None else None
    except Exception:
        return None


async def fetch_food_kcal_per_100g(query: str) -> Optional[dict[str, Any]]:

    url = f"https://world.openfoodfacts.org/cgi/search.pl?action=process&search_terms={query}&json=true&page_size=5"

    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(url, timeout=aiohttp.ClientTimeout(total=20)) as r:
                if r.status != 200:
                    return None
                data = await r.json()
    except Exception as e:
        return None

    products = data.get("products") or []
    for p in products:
        nutr = p.get("nutriments") or {}
        kcal = nutr.get("energy-kcal_100g")
        if kcal is None:
            continue
        try:
            kcal = float(kcal)
        except Exception:
            continue
        name = (p.get("product_name") or "").strip() or query
        brand = (p.get("brands") or "").strip() or None
        return {"name": name, "kcal_per_100g": kcal, "brand": brand}
    return None


async def fetch_food_by_barcode(barcode: str) -> dict | None:
    url = f"https://ru.openfoodfacts.org/api/v0/product/{barcode}.json"
    async with aiohttp.ClientSession() as session:
        async with session.get(url, timeout=15) as r:
            if r.status != 200:
                return None
            data = await r.json()

    if not data or data.get("status") != 1:
        return None

    product = data.get("product", {}) or {}
    nutr = product.get("nutriments", {}) or {}

    kcal100 = nutr.get("energy-kcal_100g")
    if kcal100 is None:
        return None

    try:
        kcal100 = float(kcal100)
    except (TypeError, ValueError):
        return None

    name = product.get("product_name_ru") or product.get("product_name") or "Продукт"
    brand = product.get("brands")

    return {"name": name, "kcal_per_100g": kcal100, "brand": brand}


def decode_barcode_from_image_bytes(img_bytes: bytes) -> str | None:
    arr = np.frombuffer(img_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return None

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    found = zbar_decode(gray)
    if not found:
        return None

    # Берём первый найденный код
    code = found[0].data.decode("utf-8", errors="ignore").strip()
    return code or None


async def _go_to_grams_state(msg: Message, state: FSMContext, info: dict):
    """
    Общий кусок логики "после получения info":
    сохраняем в FSM и спрашиваем граммы.
    """
    await state.clear()
    await state.set_state(FoodFSM.grams)
    await state.update_data(food_info=info)

    name = info["name"]
    kcal100 = info["kcal_per_100g"]
    brand = info.get("brand")
    brand_txt = f" ({brand})" if brand else ""

    await msg.answer(
        f"🍽 Нашёл: {name}{brand_txt}\n"
        f"Калорийность: {kcal100} ккал на 100 г.\n\n"
        f"Сколько грамм вы съели? (например: 150)"
    )


class ProfileFSM(StatesGroup):
    weight = State()
    height = State()
    age = State()
    sex = State()
    activity = State()
    city = State()


class FoodFSM(StatesGroup):
    picture_or_text = State()
    grams = State()


storage = JsonStorage(DATA_PATH)
dp = Dispatcher()


def today_str() -> str:
    return datetime.now().date().strftime("%Y-%m-%d")


def _fmt_num(x: float, digits: int = 0) -> str:
    return f"{x:.{digits}f}"


@dp.message(Command("start"))
async def cmd_start(msg: Message):
    await msg.answer(
        "Привет! Я бот для расчета нормы воды/калорий и трекинга.\n\n"
        "Основные команды:\n"
        "• /set_profile — настроить профиль\n"
        "• /log_water <мл> — записать воду\n"
        "• /log_food <продукт> — записать еду (ккал)\n"
        "• /log_workout <тип> <мин> — записать тренировку\n"
        "• /status — прогресс за сегодня\n"
        "• /reset_day — обнулить записи за сегодня\n"
        "• /help — помощь"
    )


@dp.message(Command("help"))
async def cmd_help(msg: Message):
    await cmd_start(msg)


@dp.message(Command("set_profile"))
async def cmd_set_profile(msg: Message, state: FSMContext):
    await state.clear()
    await state.set_state(ProfileFSM.weight)
    await msg.answer("Введите ваш вес (кг), например: 80")


@dp.message(ProfileFSM.weight)
async def st_weight(msg: Message, state: FSMContext):
    try:
        w = float(msg.text.replace(",", "."))
        if not (30 <= w <= 250):
            raise ValueError
    except Exception:
        await msg.answer("Вес должен быть числом (30..250). Попробуйте ещё раз.")
        return
    await state.update_data(weight_kg=w)
    await state.set_state(ProfileFSM.height)
    await msg.answer("Введите ваш рост (см), например: 184")


@dp.message(ProfileFSM.height)
async def st_height(msg: Message, state: FSMContext):
    try:
        h = float(msg.text.replace(",", "."))
        if not (120 <= h <= 230):
            raise ValueError
    except Exception:
        await msg.answer("Рост должен быть числом (120..230). Попробуйте ещё раз.")
        return
    await state.update_data(height_cm=h)
    await state.set_state(ProfileFSM.age)
    await msg.answer("Введите ваш возраст (лет), например: 26")


@dp.message(ProfileFSM.age)
async def st_age(msg: Message, state: FSMContext):
    try:
        a = int(msg.text.strip())
        if not (10 <= a <= 120):
            raise ValueError
    except Exception:
        await msg.answer("Возраст должен быть целым числом (10..120). Попробуйте ещё раз.")
        return
    await state.update_data(age_years=a)
    await state.set_state(ProfileFSM.sex)
    await msg.answer("Укажите пол: male / female / skip (если не хотите указывать)")


@dp.message(ProfileFSM.sex)
async def st_sex(msg: Message, state: FSMContext):
    t = (msg.text or "").strip().lower()
    if t in {"male", "m", "м", "муж", "мужчина"}:
        sex = "male"
    elif t in {"female", "f", "ж", "жен", "женщина"}:
        sex = "female"
    elif t in {"skip", "пропустить", "не знаю", "нет"}:
        sex = "unspecified"
    else:
        await msg.answer("Пожалуйста, ответьте: male / female / skip")
        return

    await state.update_data(sex=sex)
    await state.set_state(ProfileFSM.activity)
    await msg.answer("Сколько минут активности у вас в день? (целое число, например 45)")


@dp.message(ProfileFSM.activity)
async def st_activity(msg: Message, state: FSMContext):
    try:
        m = int(msg.text.strip())
        if not (0 <= m <= 600):
            raise ValueError
    except Exception:
        await msg.answer("Минуты активности — целое число 0..600. Попробуйте ещё раз.")
        return
    await state.update_data(activity_min_per_day=m)
    await state.set_state(ProfileFSM.city)
    await msg.answer("В каком городе вы находитесь? (например: Moscow)")


@dp.message(ProfileFSM.city)
async def st_city(msg: Message, state: FSMContext):
    city = (msg.text or "").strip()
    if not city:
        await msg.answer("Город не может быть пустым. Попробуйте ещё раз.")
        return

    data = await state.get_data()
    w = float(data["weight_kg"])
    h = float(data["height_cm"])
    a = int(data["age_years"])
    sex = data.get("sex", "unspecified")
    act = int(data["activity_min_per_day"])

    temp_c = await fetch_current_temp_c(city)
    water_goal = calc_water_goal_ml(w, act, temp_c)
    kcal_goal = calc_calorie_goal_kcal(w, h, a, sex, act)

    prof = Profile(
        weight_kg=w,
        height_cm=h,
        age_years=a,
        activity_min_per_day=act,
        city=city,
        sex=sex,
        water_goal_ml=water_goal,
        calorie_goal_kcal=kcal_goal,
    )
    await storage.upsert_profile(msg.from_user.id, asdict(prof))

    temp_msg = f"{_fmt_num(temp_c, 1)}°C" if temp_c is not None else "не удалось получить"
    await msg.answer(
        "Профиль сохранён ✅\n\n"
        f"Город: {city} (температура: {temp_msg})\n"
        f"Норма воды: {water_goal} мл/день\n"
        f"Цель калорий: {kcal_goal} ккал/день\n\n"
        "Теперь можно записывать: /log_water, /log_food, /log_workout, /status"
    )
    await state.clear()


async def _require_profile(msg: Message) -> Optional[Profile]:
    user = await storage.get_user(msg.from_user.id)
    p = user.get("profile")
    if not p:
        await msg.answer("Сначала настройте профиль: /set_profile")
        return None
    try:
        return Profile(**p)
    except Exception:
        await msg.answer("Профиль повреждён. Пожалуйста, выполните /set_profile заново.")
        return None


@dp.message(Command("log_water"))
async def cmd_log_water(msg: Message, command: CommandObject):
    prof = await _require_profile(msg)
    if prof is None:
        return

    if not command.args:
        await msg.answer("Использование: /log_water <мл>\nНапример: /log_water 250")
        return

    try:
        ml = int(command.args.strip())
        if not (1 <= ml <= 5000):
            raise ValueError
    except Exception:
        await msg.answer("Количество воды должно быть целым числом (1..5000).")
        return

    d = today_str()
    row = await storage.get_daily(msg.from_user.id, d)
    new_ml = int(row["water_ml"]) + ml
    row = await storage.update_daily(msg.from_user.id, d, {"water_ml": new_ml})

    left = max(0, prof.water_goal_ml - new_ml)
    await msg.answer(f"💧 Записано {ml} мл.\n" f"Сегодня: {new_ml}/{prof.water_goal_ml} мл.\n" f"Осталось: {left} мл.")


@dp.message(Command("log_food"))
async def cmd_log_food(msg: Message, command: CommandObject, state: FSMContext):
    prof = await _require_profile(msg)
    if prof is None:
        return

    # Переводим в состояние "ждём текст или фото"
    await state.clear()
    await state.set_state(FoodFSM.picture_or_text)

    await msg.answer(
        "Отправьте:\n"
        "• *название еды* текстом (например: `банан`)\n"
        "или\n"
        "• *картинку*, где хорошо виден *штрих-код*.\n\n"
        "Я найду продукт и потом спрошу, сколько грамм вы съели.",
        parse_mode="Markdown",
    )


@dp.message(FoodFSM.picture_or_text)
async def st_food_name_or_barcode(msg: Message, state: FSMContext):
    prof = await _require_profile(msg)
    if prof is None:
        await state.clear()
        return

    if msg.text and msg.text.strip():
        query = msg.text.strip()
        info = await fetch_food_kcal_per_100g(query)
        if not info:
            await msg.answer(
                "Не смог найти калорийность. Попробуйте другой запрос "
                "(лучше на английском или бренд), или пришлите фото штрих-кода."
            )
            return

        await _go_to_grams_state(msg, state, info)
        return

    if msg.photo:
        photo = msg.photo[-1]

        buf = BytesIO()
        await msg.bot.download(photo.file_id, destination=buf)
        img_bytes = buf.getvalue()

        barcode = decode_barcode_from_image_bytes(img_bytes)
        if not barcode:
            await msg.answer(
                "Не смог распознать штрих-код 😕\n"
                "Попробуйте другое фото: ближе, ровнее, без бликов, чтобы код был резкий."
            )
            return

        info = await fetch_food_by_barcode(barcode)
        if not info:
            await msg.answer(
                f"Штрих-код: `{barcode}`\n"
                "Продукт не найден в OpenFoodFacts RU или нет калорийности на 100 г.\n"
                "Попробуйте другой продукт/фото или отправьте название текстом.",
                parse_mode="Markdown",
            )
            return

        await _go_to_grams_state(msg, state, info)
        return

    await msg.answer("Нужно прислать *текст* (название еды) или *фото* со штрих-кодом.", parse_mode="Markdown")


@dp.message(FoodFSM.grams)
async def st_food_grams(msg: Message, state: FSMContext):
    prof = await _require_profile(msg)
    if prof is None:
        await state.clear()
        return

    try:
        grams = float(msg.text.replace(",", "."))
        if not (1 <= grams <= 3000):
            raise ValueError
    except Exception:
        await msg.answer("Граммы должны быть числом (1..3000). Попробуйте ещё раз.")
        return

    data = await state.get_data()
    info = data.get("food_info") or {}
    kcal100 = float(info["kcal_per_100g"])
    name = info.get("name") or "продукт"

    kcal = kcal100 * grams / 100.0

    d = today_str()
    row = await storage.get_daily(msg.from_user.id, d)
    new_food = float(row["food_kcal"]) + kcal
    row = await storage.update_daily(msg.from_user.id, d, {"food_kcal": new_food})

    remaining = prof.calorie_goal_kcal - (new_food - float(row.get("burned_kcal", 0.0)))
    await msg.answer(
        f"✅ Записано: {name}, {grams:g} г → {kcal:.1f} ккал.\n"
        f"Потреблено сегодня: {new_food:.1f} ккал.\n"
        f"Остаток до цели (с учётом тренировок): {remaining:.0f} ккал."
    )
    await state.clear()


@dp.message(Command("log_workout"))
async def cmd_log_workout(msg: Message, command: CommandObject):
    prof = await _require_profile(msg)
    if prof is None:
        return

    if not command.args:
        await msg.answer("Использование: /log_workout <тип> <мин>\nНапример: /log_workout бег 30")
        return

    parts = command.args.strip().split()
    if len(parts) < 2:
        await msg.answer("Нужно указать тип и длительность (в мин). Например: /log_workout бег 30")
        return

    try:
        minutes = int(parts[-1])
        if not (1 <= minutes <= 600):
            raise ValueError
    except Exception:
        await msg.answer("Длительность должна быть целым числом (1..600).")
        return

    workout_type = " ".join(parts[:-1]).strip()
    burned = kcal_burned_by_workout(prof.weight_kg, minutes, workout_type)

    extra_water = (minutes // 30) * 200

    d = today_str()
    row = await storage.get_daily(msg.from_user.id, d)
    new_burned = float(row["burned_kcal"]) + burned
    row = await storage.update_daily(msg.from_user.id, d, {"burned_kcal": new_burned})

    await msg.answer(
        f"🏃 Записано: {workout_type}, {minutes} мин.\n"
        f"Сожжено: ~{burned:.1f} ккал.\n"
        f"Суммарно сожжено сегодня: {new_burned:.1f} ккал.\n"
        + (f"Рекомендация: выпейте ещё +{extra_water} мл воды за тренировку." if extra_water > 0 else "")
    )


@dp.message(Command("status"))
async def cmd_status(msg: Message):
    prof = await _require_profile(msg)
    if prof is None:
        return

    d = today_str()
    row = await storage.get_daily(msg.from_user.id, d)
    water = int(row["water_ml"])
    food = float(row["food_kcal"])
    burned = float(row["burned_kcal"])

    net = food - burned
    water_left = max(0, prof.water_goal_ml - water)
    kcal_left = prof.calorie_goal_kcal - net

    await msg.answer(
        f"📊 Статус за {d}:\n\n"
        f"💧 Вода: {water}/{prof.water_goal_ml} мл (осталось {water_left} мл)\n"
        f"🍽 Еда: {food:.1f} ккал\n"
        f"🔥 Тренировки: -{burned:.1f} ккал\n"
        f"⚖️ Итог (еда - тренировки): {net:.1f} ккал\n"
        f"🎯 Остаток до цели: {kcal_left:.0f} ккал"
    )


@dp.message(Command("reset_day"))
async def cmd_reset_day(msg: Message):
    prof = await _require_profile(msg)
    if prof is None:
        return
    d = today_str()
    await storage.reset_day(msg.from_user.id, d)
    await msg.answer(f"Ок! Записи за {d} обнулены ✅")


async def main() -> None:
    if not BOT_TOKEN:
        raise RuntimeError("TELEGRAM_BOT_TOKEN is not set")

    logging.basicConfig(level=logging.INFO)
    bot = Bot(token=BOT_TOKEN)
    logging.info("Starting bot polling...")
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
