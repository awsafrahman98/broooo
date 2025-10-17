import os
import asyncio
import logging
import backoff            # small helper lib, add to requirements
import discord
from discord.ext import commands
from openai import OpenAI

# -------------------- Configuration (from env) --------------------
DISCORD_TOKEN = os.getenv("DISCORD_TOKEN")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
# If set, only replies in this channel. Use channel ID as a number string.
TARGET_CHANNEL_ID = os.getenv("TARGET_CHANNEL_ID", "")
# If TARGET_CHANNEL_ID is empty, bot replies when:
# - mentioned (contains bot mention), or
# - message starts with BOT_PREFIX
BOT_PREFIX = os.getenv("BOT_PREFIX", "!")
# limit concurrent OpenAI requests
MAX_CONCURRENT_REQUESTS = int(os.getenv("MAX_CONCURRENT_REQUESTS", "2"))

# -------------------- Logging --------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("banglishbot")

# -------------------- Discord setup --------------------
intents = discord.Intents.default()
intents.message_content = True
bot = commands.Bot(command_prefix=BOT_PREFIX, intents=intents)

# -------------------- OpenAI setup --------------------
client = OpenAI(api_key=OPENAI_API_KEY)

# Semaphore to limit concurrent requests
sema = asyncio.Semaphore(MAX_CONCURRENT_REQUESTS)

# System prompt: funny + Banglish + logical
SYSTEM_PROMPT = (
    "You are a funny, chill Bangladeshi Discord bot. Reply in Banglish (mix of Bangla + English). "
    "Be casual, add small jokes/emoji, but also be accurate and logical when user asks serious questions. "
    "Keep replies short-to-medium length suitable for chat. Avoid unsafe content."
)

# -------------------- Helpers --------------------
def should_respond_to(message: discord.Message) -> bool:
    # ignore bots
    if message.author.bot:
        return False
    # if allowed channel configured
    if TARGET_CHANNEL_ID:
        try:
            return str(message.channel.id) == str(TARGET_CHANNEL_ID)
        except Exception:
            return False
    # otherwise respond only when mentioned or startswith prefix or is DM
    if isinstance(message.channel, discord.DMChannel):
        return True
    if bot.user and bot.user.mentioned_in(message):
        return True
    if message.content.strip().startswith(BOT_PREFIX):
        return True
    return False

# backoff policy for OpenAI calls
@backoff.on_exception(backoff.expo, Exception, max_tries=3, factor=2, jitter=0.5)
async def ask_openai(messages):
    # runs in thread-safe sync; the OpenAI client is sync-like here
    return client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=messages,
        max_tokens=300
    )

# -------------------- Events --------------------
@bot.event
async def on_ready():
    logger.info(f"✅ Logged in as {bot.user} (ID: {bot.user.id})")

@bot.event
async def on_message(message: discord.Message):
    if message.author == bot.user:
        return

    if not should_respond_to(message):
        return

    # Extract user_text: if prefix used, remove it
    content = message.content.strip()
    if content.startswith(BOT_PREFIX):
        content = content[len(BOT_PREFIX):].strip()
    # If the message only mentions bot (no extra text), give a short prompt
    if content == "" and message.mentions:
        content = "Salaam bro, tui ki bolte chas?"  # triggers greeting

    # Build conversation
    messages_payload = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": content}
    ]

    # Acquire semaphore and call OpenAI with retries
    async with sema:
        try:
            # call OpenAI (with backoff wrapper)
            response = await ask_openai(messages_payload)
            # safe extraction
            reply = None
            try:
                reply = response.choices[0].message.content
            except Exception:
                # fallback if response is dict-like
                data = response
                if isinstance(data, dict) and "choices" in data and len(data["choices"]) > 0:
                    reply = data["choices"][0].get("message", {}).get("content", "")
            if not reply:
                reply = "Areh bhai, ami kichu bujhina — abar bolo 😅"

            # send reply (if long, trim and add note)
            if len(reply) > 1900:
                reply = reply[:1900] + "\n\n... (reply trimmed)"

            await message.channel.send(reply)

        except Exception as e:
            logger.exception("OpenAI or runtime error")
            # send friendly error message but not huge traceback
            safe_msg = f"Areh bhai, kichu problem hoise 😅\nError: {str(e)[:300]}"
            try:
                await message.channel.send(safe_msg)
            except Exception:
                # last fallback: log only
                logger.error("Could not send error message to Discord")

# -------------------- Optional command to set personality (admin only) --------------------
@bot.command(name="setprompt")
@commands.is_owner()
async def setprompt(ctx, *, new_prompt: str):
    """Owner-only: change the system prompt at runtime (not persistent)."""
    global SYSTEM_PROMPT
    SYSTEM_PROMPT = new_prompt
    await ctx.send("System prompt updated.")

# -------------------- Run --------------------
if __name__ == "__main__":
    if not DISCORD_TOKEN or not OPENAI_API_KEY:
        logger.error("DISCORD_TOKEN and OPENAI_API_KEY must be set as environment variables.")
        raise SystemExit("Missing environment variables")
    bot.run(DISCORD_TOKEN)
