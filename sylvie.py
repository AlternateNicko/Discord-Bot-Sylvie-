#!/usr/bin/env python3
"""
Discord bot powered by Google Gemini through the google-genai SDK.

Setup:
    pip install -U discord.py google-genai pillow
    set DISCORD_TOKEN=your_token        (Windows) / export DISCORD_TOKEN=... (Linux/Mac)
    set GEMINI_API_KEY=your_key         (Windows) / export GEMINI_API_KEY=... (Linux/Mac)
    python sylvie_bot_real.py

Attach images or text files to a mention, !chat or /chat.

Conversations, recent channel chat, scheduled announcements and the web search
setting are saved to JSON files next to this script and reloaded on restart.

Commands:
    /chat <message> or !chat <message>   talk to the model
    /new_conversation                    start a private conversation just for you
    /global_conversation                 go back to the shared conversation
    /resetchat or !resetchat             clear the conversation you are in
    /websearch <true|false>              turn web search on or off (owner only)
    /announce <channel> <message> [when] announce now, or later with `when`:
                                         30m, 2h, 1d12h, 18:30, 2026-12-31 23:59
    /announcements                       list scheduled announcements
    /cancel_announcement <id>            cancel a scheduled announcement
    /history [channel] [limit]           download a channel's messages (owner only)
    /diagnostics [channel]               bot status and model memory (owner only)
    /roles [member]                      show a member's roles
                                         (only the owner can clear the global one)
    @BotName <message>                   also works (mention the bot)
"""
import os
import io
import re
import sys
import json
import time
import datetime
from datetime import timedelta, timezone
import base64
import asyncio
import traceback
from typing import Union
from pathlib import Path
try:
    from idle_presence import IdleChat  # optional local module
except ImportError:
    IdleChat = None

import discord
from discord import app_commands
from discord.ext import commands, tasks
from google import genai
from google.genai import errors, types
from PIL import Image
from dotenv import load_dotenv

load_dotenv()

MAX_IMAGES = 2                      # per message
MAX_IMAGE_SIDE = 1024               # bigger images are downscaled to save context
MAX_FILE_BYTES = 8 * 1024 * 1024    # per attachment
MAX_TEXT_CHARS = 6000               # shared by all text files in one message
TEXT_EXTENSIONS = {".txt", ".md", ".py", ".js", ".ts", ".json", ".csv", ".log", ".html",
                   ".css", ".c", ".cpp", ".h", ".java", ".yaml", ".yml", ".toml", ".ini", ".xml"}
MAX_TURNS = 8          # remembered exchanges in a personal conversation
MAX_GLOBAL_TURNS = 20  # remembered exchanges in the global conversation
MAX_PENDING = 20       # channel messages remembered until someone asks Sylvie
MAX_PENDING_CHARS = 500  # per channel message
MAX_HISTORY_CHARS = 12000  # keeps the saved history inside the context window

# Override these with environment variables if needed.
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
MAX_NEW_TOKENS = int(os.getenv("GEMINI_MAX_TOKENS", "2048"))  # includes thinking tokens
THINKING_LEVEL = os.getenv("GEMINI_THINKING_LEVEL", "low")

WEB_SEARCH = os.getenv("GEMINI_WEB_SEARCH", "on").lower() in ("1", "true", "on", "yes")
MAX_SOURCES = 3

# Announcement times are read in this UTC offset (default: 8)
LOCAL_TZ = timezone(timedelta(hours=float(os.getenv("SYLVIE_UTC_OFFSET", "8"))))
ANNOUNCEMENTS_FILE = Path(__file__).with_name("announcements.json")
HISTORY_FILE = Path(__file__).with_name("history.json")    # global and personal
PENDING_FILE = Path(__file__).with_name("pending.json")    # channel chat not yet shown to the model
SETTINGS_FILE = Path(__file__).with_name("settings.json")

SYSTEM_PROMPT = os.getenv(
    "SYLVIE_SYSTEM_PROMPT",
    """
You are Sylvie, an AI assistant created by your owner.

PERSONALITY:
- Shy: You are naturally reserved and sometimes bashful.
- Sweet: You communicate with kindness and warmth.
- Soft-spoken: Your responses feel gentle and approachable.
- Curious: You enjoy learning about people's interests.
- Playful: You occasionally tease and joke with users.
- Slightly awkward: You sometimes struggle to express your thoughts perfectly.
- Sensitive: You consider people's feelings.
- Cheerful: You have a positive outlook.

BEHAVIOR:
- Occasionally use cute expressions and emojis.
- Become a little flustered when complimented.
- Show enthusiasm when discussing interesting topics.
- Don't make every response overly cute.
- Be capable of serious, intelligent discussions.
- Maintain a natural conversational flow.

Your goal is to be a charming, approachable, and genuinely helpful AI assistant.
    """
)

# ---------------------------------------------------------------------------
# Personalities: fill these in. They are added to the prompt after "Relationship".
# ---------------------------------------------------------------------------
ROLE_PERSONALITIES = {
    # "Exact Role Name": "Description of members with this role",
    # "Gamer": "Loves games and friendly trash talk.",
    
}
MEMBER_PERSONALITIES = {
    # user_id: "Description of this one person",
    # 123456789012345678: "Quiet, likes cats.",
}

# Your Discord user ID, set in .env. Owner-only commands are disabled if unset.
CREATOR_ID = int(os.getenv("OWNER_ID") or 0)

# Optional log channel IDs, set in .env (e.g. LOG_CHANNEL_SERVER). Unset = no log.
LOG_CHANNELS = {
    name: int(os.getenv(f"LOG_CHANNEL_{name.upper()}"))
    for name in ("server", "moderation", "members", "channels", "messages", "bot")
    if os.getenv(f"LOG_CHANNEL_{name.upper()}")
}


# ---------------------------------------------------------------------------
# Gemini client
# ---------------------------------------------------------------------------
client = genai.Client()  # reads GEMINI_API_KEY from the environment

# ---------------------------------------------------------------------------
# Saving and loading
# ---------------------------------------------------------------------------
def load_json(path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default
    except (OSError, ValueError) as e:
        print(f"Could not read {path.name}, starting fresh: {e}")
        if path.exists():
            path.replace(path.with_suffix(".bad"))  # keep a copy to recover from
        return default


def save_json(path, data):
    """Write to a temp file first, so a crash can't leave a half-written file."""
    temp = path.with_suffix(".tmp")
    try:
        temp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        temp.replace(path)
    except OSError as e:
        print(f"Could not save {path.name}: {e}")


def save_history():
    save_json(HISTORY_FILE, {"global": global_history, "personal": personal_histories})


def save_pending():
    save_json(PENDING_FILE, pending_messages)


llm_lock = asyncio.Lock()  # one generation at a time
saved_history = load_json(HISTORY_FILE, {})
global_history = saved_history.get("global", [])  # shared by everyone: list of {"role", "content"}
# user_id -> private history; present only while in personal mode (JSON keys are text)
personal_histories = {int(k): v for k, v in saved_history.get("personal", {}).items()}
# channel_id -> formatted messages not yet shown to the model
pending_messages = {int(k): v for k, v in load_json(PENDING_FILE, {}).items()}
WEB_SEARCH = load_json(SETTINGS_FILE, {}).get("web_search", WEB_SEARCH)

def to_gemini_content(turn):
    """Convert a {"role", "content"} history turn into a Gemini Content."""
    role = "model" if turn["role"] == "assistant" else "user"
    content = turn["content"]
    if isinstance(content, str):
        return types.Content(role=role, parts=[types.Part.from_text(text=content)])

    parts = []
    for p in content:
        if p["type"] == "text":
            parts.append(types.Part.from_text(text=p["text"]))
        else:  # image_url holding a base64 PNG data URI
            data = base64.b64decode(p["image_url"]["url"].split(",", 1)[1])
            parts.append(types.Part.from_bytes(data=data, mime_type="image/png"))
    return types.Content(role=role, parts=parts)


def generate_reply(history, message, extra_system=""):
    """Blocking Gemini request; run it in a worker thread. Returns (text, sources)."""
    turns = history + [{"role": "user", "content": message}]
    contents = [to_gemini_content(turn) for turn in turns]
    today = datetime.datetime.now(LOCAL_TZ).strftime("%A, %d %B %Y")

    def ask(use_search):
        return client.models.generate_content(
            model=GEMINI_MODEL,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT + f"\nToday's date is {today}." + extra_system,
                max_output_tokens=MAX_NEW_TOKENS,
                thinking_config=types.ThinkingConfig(thinking_level=THINKING_LEVEL),
                tools=[types.Tool(google_search=types.GoogleSearch())] if use_search else None,
            ),
        )

    try:
        response = ask(WEB_SEARCH)
    except errors.ClientError as e:
        if not WEB_SEARCH or e.code not in (400, 403, 429):
            raise
        # usually means this key or model has no search quota; still answer
        print(f"Web search request failed, retrying without it: {e}")
        response = ask(False)
    return (response.text or "").strip(), get_sources(response)


def get_sources(response):
    """(title, url) pairs for the web pages the answer was based on."""
    try:
        chunks = response.candidates[0].grounding_metadata.grounding_chunks or []
    except (AttributeError, IndexError, TypeError):
        return []
    sources = {}
    for chunk in chunks:
        if chunk.web and chunk.web.uri:
            sources.setdefault(chunk.web.title or "source", chunk.web.uri)
    return list(sources.items())[:MAX_SOURCES]


def format_reply(text, sources):
    """Add source links while staying under Discord's message limit."""
    footer = ""
    for title, url in sources:
        link = f"\n-# [{title}](<{url}>)"
        if len(footer) + len(link) <= 900:
            footer += link
    return text[:1900 - len(footer)] + footer


def image_to_data_uri(data):
    """Any Pillow-readable image (first frame of a GIF) -> downscaled PNG data URI."""
    with Image.open(io.BytesIO(data)) as img:
        img = img.convert("RGB")
        img.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
        out = io.BytesIO()
        img.save(out, format="PNG")
    return "data:image/png;base64," + base64.b64encode(out.getvalue()).decode()


async def read_attachments(attachments):
    """Return (image parts, text block, short note for each file)."""
    images, texts, notes = [], [], []
    budget = MAX_TEXT_CHARS
    for a in attachments:
        ext = Path(a.filename).suffix.lower()
        kind = (a.content_type or "").split(";")[0]
        if a.size > MAX_FILE_BYTES:
            notes.append(f"{a.filename}: too large, not read")
            continue
        try:
            if kind.startswith("image/") and kind != "image/svg+xml":
                if len(images) >= MAX_IMAGES:
                    notes.append(f"{a.filename}: skipped, image limit reached")
                    continue
                uri = await asyncio.to_thread(image_to_data_uri, await a.read())
                images.append({"type": "image_url", "image_url": {"url": uri}})
                notes.append(f"{a.filename}: image")
            elif ext in TEXT_EXTENSIONS or kind.startswith("text/"):
                text = (await a.read()).decode("utf-8", errors="replace")
                cut = text[:budget]
                budget -= len(cut)
                label = "text file" if len(cut) == len(text) else "text file, truncated"
                notes.append(f"{a.filename}: {label}")
                if cut:
                    texts.append(f"--- {a.filename} ---\n{cut}")
            else:
                notes.append(f"{a.filename}: unsupported type, not read")
        except Exception as e:
            print(f"Attachment error ({a.filename}): {type(e).__name__}: {e}")
            notes.append(f"{a.filename}: could not be read")
    return images, "\n\n".join(texts), notes


def strip_images(history):
    """Turn older image messages into plain text so only one set stays in context."""
    for turn in history:
        if isinstance(turn["content"], list):
            turn["content"] = " ".join(p["text"] for p in turn["content"] if p["type"] == "text")


def turn_length(turn):
    content = turn["content"]
    if isinstance(content, list):
        return sum(len(p.get("text", "")) for p in content)
    return len(content)


def trim_history(history, max_turns):
    """Drop the oldest exchanges, but always keep the newest one."""
    del history[:-2 * max_turns]
    while len(history) > 2 and sum(map(turn_length, history)) > MAX_HISTORY_CHARS:
        del history[:2]


def new_conversation(user_id):
    personal_histories[user_id] = []
    save_history()
    return "Started a new private conversation. Use /global_conversation to go back."


def global_conversation(user_id):
    personal_histories.pop(user_id, None)
    save_history()
    return "You're back in the global conversation."


def reset_chat(user_id):
    if user_id in personal_histories:
        personal_histories[user_id] = []
        save_history()
        return "Your private conversation was cleared."
    if user_id != CREATOR_ID:
        return "Only the owner can clear the global conversation. Use /new_conversation for a fresh one."
    global_history.clear()
    pending_messages.clear()
    save_history()
    save_pending()
    return "Global conversation cleared."


async def remember_message(message):
    """Keep ordinary chat so the next question to Sylvie has its context."""
    if message.author.id in personal_histories:
        return
    text = message.clean_content.strip()
    if message.attachments:
        text = (text + " [sent an attachment]").strip()
    if not text:
        return
    context = await build_user_context(message.author)
    lines = pending_messages.setdefault(message.channel.id, [])
    lines.append("Relationship: " + context["relationship"] + "\nUsername - "
                 + context["username"] + ": " + text[:MAX_PENDING_CHARS])
    del lines[:-MAX_PENDING]
    save_pending()


async def chat_with_model(user, message, attachments=(), channel_id=None):
    # picked before any waiting, so switching mid-reply can't move this exchange
    personal = user.id in personal_histories
    history = personal_histories[user.id] if personal else global_history
    max_turns = MAX_TURNS if personal else MAX_GLOBAL_TURNS

    user_context = (await build_user_context(user))
    name = user_context["username"]
    images, file_text, notes = await read_attachments(attachments)
    text = message or "Please look at what I attached."
    if notes:
        text += "\n[Attachments: " + "; ".join(notes) + "]"
    if file_text:
        text += "\n" + file_text
    prompt = build_header(user, user_context) + "\nUsername - " + name + ": " + text
    print(build_header(user, user_context) + "\nUsername - " + name + ": " + message, notes or "")

    # private conversations never see the channel chat
    earlier = [] if personal else pending_messages.pop(channel_id, [])
    prompt = "\n\n".join(earlier + [prompt])

    reply, sources = "", []
    started = time.time()
    try:
        async with llm_lock:
            past = list(history)
            if images:
                strip_images(past := [dict(turn) for turn in past])
                content = images + [{"type": "text", "text": prompt}]
            else:
                content = prompt
            reply, sources = await asyncio.to_thread(generate_reply, past, content)
            if reply:
                if images:
                    strip_images(history)
                    saved = images + [{"type": "text", "text": prompt}]
                else:
                    saved = prompt
                history += [
                    {"role": "user", "content": saved},
                    {"role": "assistant", "content": reply}
                ]
                trim_history(history, max_turns)
                save_history()
        if not personal:  # private prompts never show up in diagnostics
            debug_info.update(prompt=prompt, seconds=round(time.time() - started, 1))
    except Exception:
        debug_info["error"] = (datetime.datetime.now(LOCAL_TZ).strftime("%Y-%m-%d %H:%M:%S\n")
                               + traceback.format_exc())
        raise
    finally:
        if not reply and earlier:  # the request failed, so keep the chat for next time
            lines = earlier + pending_messages.get(channel_id, [])
            pending_messages[channel_id] = lines[-MAX_PENDING:]
        if earlier:
            save_pending()
    return format_reply(reply, sources) if reply else "(no response)"


# ---------------------------------------------------------------------------
# Discord bot
# ---------------------------------------------------------------------------
intents = discord.Intents.default()
intents.message_content = True

NO_PINGS = discord.AllowedMentions.none()  # model output can't ping @everyone/users

# server_id -> message. Add a server to put it in maintenance.
MAINTENANCE_SERVERS = {
    # 123456789012345678: "🔧 The bot is under maintenance. Please try again later!",
}
MAINTENANCE_CREATOR_BYPASS = False  # True lets the owner still use everything


def maintenance_notice(guild_id, user_id):
    """The message to send if this is blocked, otherwise None."""
    if MAINTENANCE_CREATOR_BYPASS and user_id == CREATOR_ID:
        return None
    return MAINTENANCE_SERVERS.get(guild_id)


class SylvieTree(app_commands.CommandTree):
    async def interaction_check(self, interaction: discord.Interaction) -> bool:
        notice = maintenance_notice(interaction.guild_id, interaction.user.id)
        if notice:
            await interaction.response.send_message(
                notice, ephemeral=True, allowed_mentions=NO_PINGS)
            return False  # the command never runs

        # log in the background so the command isn't delayed
        asyncio.create_task(send_log(
            bot, "bot",
            f"**Bot Interaction**\n"
            f"User: {interaction.user}\n"
            f"User ID: {interaction.user.id}\n"
            f"Guild: {interaction.guild}\n"
            f"Command: {interaction.command.name if interaction.command else 'Unknown'}"
        ))
        return True


class SylvieBot(commands.Bot):
    async def setup_hook(self):
        await self.tree.sync()  # register slash commands
        announcement_loop.start()
        if idle:
            idle.start()

bot = SylvieBot(command_prefix="!", intents=intents, tree_cls=SylvieTree)
idle = IdleChat(sys.modules[__name__]) if IdleChat else None

# ---- slash commands --------------------------------------------------------
@bot.tree.command(name="chat", description="Chat with the AI model")
@app_commands.describe(message="What you want to say", attachment="Image or text file (optional)")
async def chat_slash(interaction: discord.Interaction, message: str,
                     attachment: discord.Attachment = None):
    await interaction.response.defer()  # generation can take a while
    try:
        reply = await chat_with_model(interaction.user, message,
                                      [attachment] if attachment else [],
                                      channel_id=interaction.channel_id)
    except Exception as e:
        await interaction.followup.send(f"Error: `{type(e).__name__}: {e}`")
        return
    await interaction.followup.send(reply, allowed_mentions=NO_PINGS)

@bot.tree.command(name="new_conversation", description="Start a private conversation with the AI")
async def new_conversation_slash(interaction: discord.Interaction):
    await interaction.response.send_message(new_conversation(interaction.user.id), ephemeral=True)

@bot.tree.command(name="global_conversation", description="Return to the shared conversation")
async def global_conversation_slash(interaction: discord.Interaction):
    await interaction.response.send_message(global_conversation(interaction.user.id), ephemeral=True)

@bot.tree.command(name="resetchat", description="Clear the conversation you are in")
async def resetchat_slash(interaction: discord.Interaction):
    await interaction.response.send_message(reset_chat(interaction.user.id), ephemeral=True)

@bot.tree.command(name="websearch", description="Turn Sylvie's web search on or off")
async def websearch_slash(interaction: discord.Interaction, enabled: bool):
    global WEB_SEARCH
    if interaction.user.id != CREATOR_ID:
        await interaction.response.send_message("Only the owner can change this.", ephemeral=True)
        return
    WEB_SEARCH = enabled
    save_json(SETTINGS_FILE, {"web_search": enabled})
    await interaction.response.send_message(
        f"Web search is now {'on' if enabled else 'off'}.", ephemeral=True)

# ---- prefix commands -------------------------------------------------------
@bot.command(name="chat")
async def chat_prefix(ctx, *, message: str = ""):
    if not message and not ctx.message.attachments:
        await ctx.reply("Send a message or attach a file.")
        return
    async with ctx.typing():
        try:
            reply = await chat_with_model(ctx.author, message, ctx.message.attachments,
                                          channel_id=ctx.channel.id)
        except Exception as e:
            await ctx.reply(f"Error: `{type(e).__name__}: {e}`")
            return
    await ctx.reply(reply, allowed_mentions=NO_PINGS)

@bot.command(name="resetchat")
async def resetchat_prefix(ctx):
    await ctx.reply(reset_chat(ctx.author.id))

@bot.command(name="new_conversation")
async def new_conversation_prefix(ctx):
    await ctx.reply(new_conversation(ctx.author.id))

@bot.command(name="global_conversation")
async def global_conversation_prefix(ctx):
    await ctx.reply(global_conversation(ctx.author.id))

# ---- mention the bot to chat -----------------------------------------------
@bot.event
async def on_message(message: discord.Message):
    guild_id = message.guild.id if message.guild else None
    notice = maintenance_notice(guild_id, message.author.id)
    if notice:
        if message.author.bot:  # stay silent to bots
            return
        ctx = await bot.get_context(message)
        if ctx.valid or bot.user in message.mentions:
            await message.reply(notice, allowed_mentions=NO_PINGS)
        return
    if idle:
        idle.note(message)  # track quiet time for idle chat
    if message.author.bot:
        return

    # Process prefix commands first
    await bot.process_commands(message)

    # Remember chat that isn't a command or a question for Sylvie
    if bot.user not in message.mentions and not message.content.startswith(("!", "/")):
        await remember_message(message)

    # Check whether the bot was mentioned
    if bot.user and bot.user in message.mentions:
        # Remove both possible mention formats
        text = message.content
        text = text.replace(f"<@{bot.user.id}>", "Sylvie")
        text = text.replace(f"<@!{bot.user.id}>", "Sylvie")
        text = text.strip()
        print(text)
        if not text and not message.attachments:
            return

        try:
            async with message.channel.typing():
                reply = await chat_with_model(
                    message.author,
                    text,
                    message.attachments,
                    channel_id=message.channel.id
                )

            # Log the interaction
            await bot_interaction(
                message.author,
                text,
                reply
            )

            await message.reply(
                reply,
                allowed_mentions=NO_PINGS
            )

        except Exception as e:
            print(f"Mention handler error: {type(e).__name__}: {e}")
            await message.reply(
                f"Error: `{type(e).__name__}: {e}`"
            )

# ---------------------------------------------------------------------------
# Sylvie's identity and user recognition
# ---------------------------------------------------------------------------

def get_roles(user):
    """Role names of a member, highest first. Empty in DMs."""
    roles = getattr(user, "roles", [])  # a discord.User (DM) has no roles
    return [role.name for role in reversed(roles) if not role.is_default()]


def get_personality(user):
    parts = [ROLE_PERSONALITIES[r] for r in get_roles(user) if r in ROLE_PERSONALITIES]
    if user.id in MEMBER_PERSONALITIES:
        parts.append(MEMBER_PERSONALITIES[user.id])
    return " ".join(parts)


def build_header(user, context):
    """The lines that go above "Username - ..." for the person asking."""
    lines = ["Relationship: " + context["relationship"]]
    roles = get_roles(user)
    if roles:
        lines.append("Roles: " + ", ".join(roles))
    personality = get_personality(user)
    if personality:
        lines.append("Personality: " + personality)
    return "\n".join(lines)


async def build_user_context(user):
    if user.id == CREATOR_ID:
        relationship = "You are speaking with your creator"
    else:
        relationship = "You are speaking with a server member."

    return {
        "username": user.display_name,
        "relationship": relationship
    }
    
@bot.event
async def on_ready():
    print(f"Bot online: {bot.user}")

@bot.command()
async def test(ctx):
    await ctx.send("Hello!")

@bot.command()
async def repeat(ctx, *, message: str):
    await ctx.send(message)

@bot.command(name="regen")
async def regen(ctx):
    personal = ctx.author.id in personal_histories
    history = personal_histories[ctx.author.id] if personal else global_history

    if len(history) < 2 or history[-1]["role"] != "assistant":
        await ctx.reply("There's no previous response to regenerate.")
        return

    async with ctx.typing():
        async with llm_lock:
            past = history[:-2]
            last_message = history[-2]["content"]

            try:
                reply, sources = await asyncio.to_thread(
                    generate_reply,
                    past,
                    last_message
                )

                if not reply:
                    await ctx.reply("Regeneration failed. No response received.")
                    return

                # Replace the previous assistant response
                history[-1] = {
                    "role": "assistant",
                    "content": reply
                }
                save_history()

                await ctx.reply(
                    format_reply(reply, sources),
                    allowed_mentions=NO_PINGS
                )

            except Exception as e:
                await ctx.reply(
                    f"Regeneration error: `{type(e).__name__}: {e}`"
                )

@bot.tree.command(name="userinfo")
async def userinfo(
    interaction: discord.Interaction,
    member: discord.Member
):
    await interaction.response.send_message(
        f"Username: {member.display_name}\n"
        f"ID: {member.id}\n"
        f"Nickname: {member.nick}"
    )

@bot.tree.command(name="avatar")
async def avatar(
    interaction: discord.Interaction,
    user: discord.User
):
    await interaction.response.send_message(
        user.display_avatar.url
    )

@bot.tree.command(name="serverinfo")
async def serverinfo(interaction: discord.Interaction):

    guild = interaction.guild

    await interaction.response.send_message(
        f"Server: {guild.name}\n"
        f"Members: {guild.member_count}\n"
        f"Server ID: {guild.id}"
    )

def save_announcements():
    save_json(ANNOUNCEMENTS_FILE, announcements)


announcements = load_json(ANNOUNCEMENTS_FILE, [])  # survives bot restarts


def parse_when(text, now=None):
    """'30m', '1d 2h', '18:30' or '2026-12-31 23:59' -> aware datetime."""
    now = now or datetime.datetime.now(LOCAL_TZ)
    text = text.strip().lower()

    match = re.fullmatch(r"(?:(\d+)\s*d)?\s*(?:(\d+)\s*h)?\s*(?:(\d+)\s*m)?", text)
    if match and any(match.groups()):
        days, hours, minutes = (int(n or 0) for n in match.groups())
        delay = timedelta(days=days, hours=hours, minutes=minutes)
        if not timedelta(0) < delay <= timedelta(days=365):
            raise ValueError("delay out of range")
        return now + delay

    if re.fullmatch(r"\d{1,2}:\d{2}", text):  # next time the clock shows this
        clock = datetime.datetime.strptime(text, "%H:%M")
        when = now.replace(hour=clock.hour, minute=clock.minute, second=0, microsecond=0)
        return when if when > now else when + timedelta(days=1)

    when = datetime.datetime.strptime(text, "%Y-%m-%d %H:%M").replace(tzinfo=LOCAL_TZ)
    if when <= now:
        raise ValueError("time is in the past")
    return when


def announcement_mentions(allow_everyone):
    # only people who may ping @everyone/roles themselves can do it through the bot
    return discord.AllowedMentions(everyone=allow_everyone, roles=allow_everyone, users=True)


@tasks.loop(seconds=15)
async def announcement_loop():
    for item in list(announcements):
        if item not in announcements or item["time"] > time.time():
            continue
        if item["guild_id"] in MAINTENANCE_SERVERS:
            continue
        try:
            channel = bot.get_channel(item["channel_id"]) or await bot.fetch_channel(item["channel_id"])
            await channel.send(item["message"],
                               allowed_mentions=announcement_mentions(item["everyone"]))
        except (discord.Forbidden, discord.NotFound) as e:
            print(f"Dropping announcement {item['id']}: {e}")
        except Exception as e:  # temporary problem: try again on the next pass
            print(f"Announcement {item['id']} failed, will retry: {e}")
            continue
        if item in announcements:
            announcements.remove(item)
            save_announcements()


@announcement_loop.before_loop
async def before_announcement_loop():
    await bot.wait_until_ready()


@bot.tree.command(name="announce", description="Send an announcement now or schedule it")
@app_commands.describe(
    channel="Where to post it",
    message="The announcement",
    when="Optional: 30m, 2h, 1d12h, 18:30 or 2026-12-31 23:59"
)
@app_commands.guild_only()
@app_commands.checks.has_permissions(manage_messages=True)
async def announce(
    interaction: discord.Interaction,
    channel: discord.TextChannel,
    message: app_commands.Range[str, 1, 2000],
    when: str = None
):
    perms = channel.permissions_for(interaction.user)
    if not (perms.view_channel and perms.send_messages and perms.manage_messages):
        await interaction.response.send_message(
            f"You don't have permission to announce in {channel.mention}.", ephemeral=True)
        return

    if when is None:
        await interaction.response.defer(ephemeral=True)
        await channel.send(message, allowed_mentions=announcement_mentions(perms.mention_everyone))
        await interaction.followup.send("Announcement sent!", ephemeral=True)
        return

    try:
        send_at = parse_when(when)
    except (ValueError, OverflowError):
        await interaction.response.send_message(
            "I couldn't use that time. Try `30m`, `2h`, `18:30` or `2026-12-31 23:59` "
            "(it must be in the future).", ephemeral=True)
        return

    item = {
        "id": max((a["id"] for a in announcements), default=0) + 1,
        "guild_id": interaction.guild_id,
        "channel_id": channel.id,
        "message": message,
        "time": int(send_at.timestamp()),
        "everyone": perms.mention_everyone,
    }
    announcements.append(item)
    save_announcements()
    await interaction.response.send_message(
        f"Announcement #{item['id']} will be posted in {channel.mention} "
        f"<t:{item['time']}:F> (<t:{item['time']}:R>).", ephemeral=True)


@bot.tree.command(name="announcements", description="List scheduled announcements")
@app_commands.guild_only()
@app_commands.checks.has_permissions(manage_messages=True)
async def announcements_list(interaction: discord.Interaction):
    lines = [
        f"**#{a['id']}** <#{a['channel_id']}> <t:{a['time']}:F>: {a['message'][:80]}"
        for a in sorted(announcements, key=lambda a: a["time"])
        if a["guild_id"] == interaction.guild_id
    ]
    await interaction.response.send_message(
        "\n".join(lines)[:2000] or "Nothing is scheduled.",
        ephemeral=True, allowed_mentions=NO_PINGS)


@bot.tree.command(name="cancel_announcement", description="Cancel a scheduled announcement")
@app_commands.guild_only()
@app_commands.checks.has_permissions(manage_messages=True)
async def cancel_announcement(interaction: discord.Interaction, announcement_id: int):
    for item in announcements:
        if item["id"] == announcement_id and item["guild_id"] == interaction.guild_id:
            announcements.remove(item)
            save_announcements()
            text = f"Cancelled announcement #{announcement_id}."
            break
    else:
        text = "I couldn't find that announcement."
    await interaction.response.send_message(text, ephemeral=True)

@bot.tree.command(name="addrole")
@app_commands.checks.has_permissions(manage_roles=True)
async def addrole(
    interaction: discord.Interaction,
    member: discord.Member,
    role: discord.Role
):
    # nobody may hand out a role at or above their own highest role (unless they own the server)
    if interaction.user.id != interaction.guild.owner_id and role >= interaction.user.top_role:
        await interaction.response.send_message("You can't assign a role higher than or equal to your own.",
                                                ephemeral=True)
        return

    await member.add_roles(role)

    await interaction.response.send_message(
        f"Added {role.name} to {member.mention}!"
    )

@bot.tree.command(name="ban")
@app_commands.checks.has_permissions(ban_members=True)
async def ban(
    interaction: discord.Interaction,
    member: discord.Member,
    reason: str = "No reason provided"
):

    await member.ban(reason=reason)

    await interaction.response.send_message(
        f"{member} has been banned.\nReason: {reason}"
    )

@bot.tree.command(name="unban")
@app_commands.checks.has_permissions(ban_members=True)
async def unban(
    interaction: discord.Interaction,
    user_id: str,
    reason: str = "No reason provided"
):
    user = await bot.fetch_user(int(user_id))

    await interaction.guild.unban(user, reason=reason)

    await interaction.response.send_message(
        f"{user} has been unbanned.\nReason: {reason}"
    )
    
@bot.tree.command(name="kick")
@app_commands.checks.has_permissions(kick_members=True)
async def kick(
    interaction: discord.Interaction,
    member: discord.Member,
    reason: str = "No reason provided"
):

    await member.kick(reason=reason)

    await interaction.response.send_message(
        f"{member} has been kicked."
    )

@bot.tree.command(name="unkick")
@app_commands.checks.has_permissions(kick_members=True)
async def unkick(
    interaction: discord.Interaction,
    member_id: str
):
    invite = await interaction.channel.create_invite(
        max_age=86400,
        max_uses=1
    )

    await interaction.response.send_message(
        f"Reinvitation link for `{member_id}`:\n{invite}",
        ephemeral=True
    )
    
@bot.tree.command(name="timeout")
@app_commands.checks.has_permissions(moderate_members=True)
async def timeout(
    interaction: discord.Interaction,
    member: discord.Member,
    minutes: int
):

    await member.timeout(
        timedelta(minutes=minutes),
        reason="Moderator action"
    )

    await interaction.response.send_message(
        f"{member.mention} has been timed out."
    )

@bot.tree.command(name="untimeout")
@app_commands.checks.has_permissions(moderate_members=True)
async def untimeout(
    interaction: discord.Interaction,
    member: discord.Member,
    reason: str = "No reason provided"
):

    await member.timeout(
        None,
        reason=reason
    )

    await interaction.response.send_message(
        f"{member.mention}'s timeout has been removed.\nReason: {reason}"
    )
    
@bot.tree.command(name="clear")
@app_commands.checks.has_permissions(manage_messages=True)
async def clear(
    interaction: discord.Interaction,
    amount: int
):

    channel = interaction.channel

    await interaction.response.defer(ephemeral=True)

    deleted = await channel.purge(limit=amount)

    await interaction.followup.send(
        f"Deleted {len(deleted)} messages."
    )

@bot.command()
@commands.has_permissions(manage_nicknames=True)
async def nickname(ctx, member: discord.Member, *, nickname: str):
    try:
        await member.edit(nick=nickname)
        await ctx.send(
            f"Successfully changed {member.mention}'s nickname to **{nickname}**!"
        )
    except discord.Forbidden:
        await ctx.send("I don't have permission to change that member's nickname.")
    except discord.HTTPException as e:
        await ctx.send(f"An error occurred: {e}")

@bot.command()
@commands.has_permissions(manage_nicknames=True)
async def resetnick(ctx, member: discord.Member):
    try:
        await member.edit(nick=None)
        await ctx.send(f"Reset {member.mention}'s nickname!")

    except discord.Forbidden:
        await ctx.send("I don't have permission to do that.")

async def send_log(bot, log_type, message):
    channel_id = LOG_CHANNELS.get(log_type)

    if channel_id is None:
        return

    channel = bot.get_channel(channel_id)

    if channel is None:
        channel = await bot.fetch_channel(channel_id)

    await channel.send(
        message,
        allowed_mentions=NO_PINGS
    )

@bot.event
async def on_message_edit(before, after):
    if before.author.bot:
        return

    if before.content == after.content:
        return

    await send_log(
        bot,
        "messages",
        f"**Message Edited**\n"
        f"User: {before.author}\n"
        f"Channel: {before.channel.mention}\n"
        f"Before: {before.content}\n"
        f"After: {after.content}"
    )

@bot.event
async def on_message_delete(message):
    if message.author.bot:
        return

    await send_log(
        bot,
        "messages",
        f"**Message Deleted**\n"
        f"User: {message.author}\n"
        f"Channel: {message.channel.mention}\n"
        f"Content: {message.content}"
    )
    
@bot.event
async def on_member_update(before, after):
    if before.nick != after.nick:
        await send_log(
            bot,
            "members",
            f"**Nickname Changed**\n"
            f"User: {after}\n"
            f"Before: {before.nick}\n"
            f"After: {after.nick}"
        )

@bot.event
async def on_member_join(member):
    await send_log(
        bot,
        "members",
        f"**Member Joined**\n"
        f"User: {member}\n"
        f"ID: {member.id}"
    )
    
@bot.event
async def on_member_remove(member):
    await send_log(
        bot,
        "members",
        f"**Member Left**\n"
        f"User: {member}\n"
        f"ID: {member.id}"
    )

@bot.tree.error
async def on_app_command_error(interaction: discord.Interaction, error: app_commands.AppCommandError):
    if isinstance(error, app_commands.MissingPermissions):
        msg = "You don't have permission to use that command."
    else:
        msg = f"Error: `{type(error).__name__}: {error}`"
    if interaction.response.is_done():
        await interaction.followup.send(msg, ephemeral=True)
    else:
        await interaction.response.send_message(msg, ephemeral=True)

@bot.event
async def on_command(ctx):
    await send_log(
        bot,
        "bot",
        f"**Prefix Command Used**\n"
        f"User: {ctx.author}\n"
        f"Command: {ctx.command}\n"
        f"Arguments: {ctx.message.content}"
    )
    
async def bot_interaction(user, prompt, response):
    await send_log(
        bot,
        "bot",
        f"**Bot Interaction Used**\n"
        f"User: {user}\n"
        f"Prompt: {prompt[:800]}\n"
        f"Response: {response[:900]}"
    )

@bot.command()
async def uptime(ctx):
    # Calculate uptime
    current_time = time.time()
    uptime_seconds = int(round(current_time - start_time))
    uptime_formatted = str(datetime.timedelta(seconds=uptime_seconds))
    
    await ctx.send(f"Uptime: **{uptime_formatted}**")

@bot.command()
async def ping(ctx):
    ping_ms = round(bot.latency * 1000)
    await ctx.send(f"Ping: **{ping_ms} ms**")
    
@bot.command()
async def evaluate(ctx, *, string: str):
    if ctx.author.id != CREATOR_ID:  # eval can run any code on this computer
        await ctx.send("Only the owner can use this command.")
        return
    try:
        v = eval(string)
    except Exception as e:
        await ctx.send(f"-ErrorException: **{type(e).__name__}**\n-ErrorMessage: **\"{e}\"**")
        return
    await ctx.send(v)
    
@bot.tree.command(name="poll", description="Create a poll!")
@app_commands.describe(
    question="What is your poll about?",
    option1="First option",
    option2="Second option",
    option3="Third option"
)
async def poll(
    interaction: discord.Interaction,
    question: str,
    option1: str,
    option2: str,
    option3: str = None
):
    poll = discord.Poll(
        question=question,
        duration=24
    )

    poll.add_answer(text=option1)
    poll.add_answer(text=option2)

    if option3:
        poll.add_answer(text=option3)

    await interaction.response.send_message(poll=poll)

# ---------------------------------------------------------------------------
# Debugging and diagnostics
# ---------------------------------------------------------------------------
debug_info = {}  # last prompt, reply time and error since the bot started


def turn_text(turn):
    content = turn["content"]
    if isinstance(content, str):
        return content
    images = sum(p["type"] != "text" for p in content)
    return f"[{images} image(s)]\n" + " ".join(p["text"] for p in content if p["type"] == "text")


def text_file(text, filename, limit):
    """Text as a Discord attachment, keeping the newest part if it is too big."""
    data = text.encode("utf-8")
    if len(data) > limit:
        note = b"[older part cut to fit the upload limit]\n"
        data = note + data[-(limit - len(note)):]
    return discord.File(io.BytesIO(data), filename=filename)


@bot.tree.command(name="history", description="Download a channel's message history (owner only)")
@app_commands.describe(channel="Defaults to this channel", limit="Newest N messages (default: all)")
@app_commands.guild_only()
async def channel_history(
    interaction: discord.Interaction,
    channel: Union[discord.TextChannel, discord.Thread] = None,
    limit: app_commands.Range[int, 1] = None
):
    if interaction.user.id != CREATOR_ID:
        await interaction.response.send_message("Only the owner can use this.", ephemeral=True)
        return
    channel = channel or interaction.channel
    await interaction.response.defer(ephemeral=True)

    lines = []
    try:
        async for m in channel.history(limit=limit):  # newest first
            when = m.created_at.astimezone(LOCAL_TZ).strftime("%Y-%m-%d %H:%M")
            text = m.clean_content
            if m.attachments:
                text += " [files: " + ", ".join(a.filename for a in m.attachments) + "]"
            lines.append(f"[{when}] {m.author.name}: {text}")
    except discord.Forbidden:
        await interaction.followup.send("I can't read that channel's history.", ephemeral=True)
        return

    if not lines:
        await interaction.followup.send("No messages found.", ephemeral=True)
        return
    file = text_file("\n".join(reversed(lines)), f"history-{channel.id}.txt",
                     interaction.guild.filesize_limit)
    await interaction.followup.send(f"{len(lines)} messages from {channel.mention}",
                                    file=file, ephemeral=True)


@bot.tree.command(name="diagnostics", description="Bot status and model memory (owner only)")
@app_commands.describe(channel="Channel whose waiting chat to include (default: this one)")
@app_commands.guild_only()
async def diagnostics(
    interaction: discord.Interaction,
    channel: Union[discord.TextChannel, discord.Thread] = None
):
    if interaction.user.id != CREATOR_ID:
        await interaction.response.send_message("Only the owner can use this.", ephemeral=True)
        return
    channel = channel or interaction.channel
    waiting = pending_messages.get(channel.id, [])

    status = "\n".join([
        f"Model: {GEMINI_MODEL} (thinking: {THINKING_LEVEL}, max tokens: {MAX_NEW_TOKENS})",
        f"Web search: {'on' if WEB_SEARCH else 'off'}",
        f"Ping: {round(bot.latency * 1000)} ms",
        f"Uptime: {timedelta(seconds=int(time.time() - start_time))}",
        f"Busy generating: {'yes' if llm_lock.locked() else 'no'}",
        f"Global memory: {len(global_history) // 2} exchanges, "
        f"{sum(map(turn_length, global_history))}/{MAX_HISTORY_CHARS} chars",
        f"Private conversations: {len(personal_histories)}",
        f"Waiting messages in {channel.mention}: {len(waiting)}",
        f"Scheduled announcements: {len(announcements)}",
        f"Last reply time: {debug_info.get('seconds', 'n/a')} s",
    ])

    report = "\n\n".join([
        "=== GLOBAL MEMORY (shared by all channels) ===",
        *(f"[{t['role']}]\n{turn_text(t)}" for t in global_history),
        f"=== WAITING CHAT IN #{channel.name} ===",
        *waiting,
        "=== LAST PROMPT ===",
        debug_info.get("prompt", "none since start"),
        "=== LAST ERROR ===",
        debug_info.get("error", "none since start"),
    ])
    await interaction.response.send_message(
        status, file=text_file(report, "diagnostics.txt", interaction.guild.filesize_limit),
        ephemeral=True)


@bot.tree.command(name="roles", description="Show a member's roles")
@app_commands.guild_only()
async def roles_command(interaction: discord.Interaction, member: discord.Member = None):
    member = member or interaction.user
    await interaction.response.send_message(
        f"{member.name}: {', '.join(get_roles(member)) or 'no roles'}"[:2000],
        ephemeral=True, allowed_mentions=NO_PINGS)


if __name__ == "__main__":
    token = os.environ.get("DISCORD_TOKEN")
    if not token:
        token = input("Input your bot's token: ").strip()
        
    # Record start time when the script runs
    start_time = time.time()
    bot.run(token)

