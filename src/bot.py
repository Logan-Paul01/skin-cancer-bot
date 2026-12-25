"""Telegram bot: photo -> classification -> plain-language info -> disclaimer."""

from __future__ import annotations

import logging
import os
from pathlib import Path

from telegram import Update
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters

from explain import explain
from predict import predict

logging.basicConfig(level=logging.INFO)
LOG = logging.getLogger("skin-cancer-bot")

MODEL_PATH = os.environ.get("MODEL_PATH", "checkpoints/best.pt")

DISCLAIMER = (
    "This is an educational demo, not a diagnosis and not medical advice. "
    "A photo cannot replace a doctor's exam. If a mole is new, changing, bleeding or asymmetric, "
    "or you are worried, see a dermatologist."
)

WELCOME = (
    "Send me a clear, well-lit photo of a skin lesion (close-up, in focus). "
    "I will show the top 3 possibilities from a model trained on HAM10000 and some general information. "
    "This is not a diagnosis.\n\n" + DISCLAIMER
)


def format_reply(preds, info: str) -> str:
    lines = ["Top possibilities (NOT a diagnosis):"]
    for i, p in enumerate(preds, 1):
        lines.append(f"{i}. {p['name']} - {p['p'] * 100:.0f}% ({p['risk']})")
    lines.append("")
    lines.append(f"About {preds[0]['name']}:")
    lines.append(info)
    lines.append("")
    lines.append(DISCLAIMER)
    return "\n".join(lines)


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(WELCOME)


async def on_photo(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    msg = update.message
    if not msg or not msg.photo:
        return
    await msg.reply_text("Looking at the image...")
    photo = msg.photo[-1]
    try:
        f = await photo.get_file()
        tmp = Path(f"tmp_{photo.file_unique_id}.jpg")
        await f.download_to_drive(str(tmp))
        preds = predict(tmp, MODEL_PATH, topk=3)
        info = explain(preds[0]["code"])
        await msg.reply_text(format_reply(preds, info))
        tmp.unlink(missing_ok=True)
    except FileNotFoundError:
        await msg.reply_text("The model file is not loaded yet (checkpoints/best.pt). Ask the owner to run the training first.")
    except Exception as exc:  # noqa: BLE001
        LOG.exception("failed")
        await msg.reply_text("Something went wrong while reading that image. Try another photo.")


def main() -> None:
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    if not token:
        raise SystemExit("Set TELEGRAM_BOT_TOKEN first (cp .env.example .env)")
    app = Application.builder().token(token).build()
    app.add_handler(CommandHandler(["start", "help"], start))
    app.add_handler(MessageHandler(filters.PHOTO, on_photo))
    app.run_polling(allowed_updates=["message"])


if __name__ == "__main__":
    main()
