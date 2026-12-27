"""Online/offline member lists and idle chatting for the bot."""
import asyncio
import random
import re
import time

import discord
from discord.ext import tasks

IDLE_SECONDS = 5 * 60       # no idle chat before this much quiet
CHECK_SECONDS = 10          # how often to roll the dice
BASE_CHANCE = 0.1          # chance per check at 5 minutes
CHANCE_PER_MINUTE = 0.05   # added for every further quiet minute
MAX_CHANCE = 1
MAX_IDLE_STARTS = 10         # until a human talks again (limits API use)
IDLE_CHANNEL_ID = None      # set a channel ID to always use that channel


def idle_chance(idle_seconds):
    if idle_seconds < IDLE_SECONDS:
        return 0.0
    extra_minutes = (idle_seconds - IDLE_SECONDS) / 60
    return min(MAX_CHANCE, BASE_CHANCE + CHANCE_PER_MINUTE * extra_minutes)


class IdleChat:
    def __init__(self, module):
        self.m = module             # the bot script using this
        self.channel_id = IDLE_CHANNEL_ID
        self.last_activity = {}     # channel_id -> time of the last message
        self.starts = 0

    # ---- online / offline ------------------------------------------------
    def presence_text(self, channel_id):
        """The two member lists added to the system prompt."""
        guild = getattr(self.m.bot.get_channel(channel_id), "guild", None)
        if guild is None:
            return ""
        online, offline = [], []
        for member in guild.members:
            if member.bot:
                continue
            group = offline if member.status == discord.Status.offline else online
            group.append(member.display_name)
        return ("\n\n## Online members\n" + (", ".join(sorted(online)) or "none")
                + "\n\n## Offline members\n" + (", ".join(sorted(offline)) or "none"))

    # ---- tracking quiet time ---------------------------------------------
    def note(self, message):
        """Call for every message the bot sees."""
        channel_id = message.channel.id
        author = message.author
        if message.guild is None or channel_id in self.m.LOG_CHANNELS.values():
            return
        if author.bot and author.id != self.m.bot.user.id:
            return
        if IDLE_CHANNEL_ID and channel_id != IDLE_CHANNEL_ID:
            return

        now = time.time()
        previous = self.last_activity.get(channel_id)
        if not author.bot:
            self.starts = 0
            self.channel_id = channel_id
        self.last_activity[channel_id] = now

    # ---- talking when idle -----------------------------------------------
    def start(self):
        self.loop.start()

    @tasks.loop(seconds=CHECK_SECONDS)
    async def loop(self):
        try:
            await self.maybe_chat()
        except Exception as e:  # one failure must not stop the loop
            print(f"Idle chat error: {type(e).__name__}: {e}")

    @loop.before_loop
    async def before_loop(self):
        await self.m.bot.wait_until_ready()
        # count quiet time from startup if a fixed channel is set
        if IDLE_CHANNEL_ID:
            self.last_activity[IDLE_CHANNEL_ID] = time.time()
        # random offset before the first check
        await asyncio.sleep(random.uniform(0, CHECK_SECONDS))

    async def maybe_chat(self):
        m, channel_id = self.m, self.channel_id
        last = self.last_activity.get(channel_id)
        if last is None or self.starts >= MAX_IDLE_STARTS or m.llm_lock.locked():
            return
        idle = time.time() - last
        if random.random() >= idle_chance(idle):
            return  # stays quiet this time
        channel = m.bot.get_channel(channel_id)
        if channel is None or not channel.permissions_for(channel.guild.me).send_messages:
            return

        goal = "Think out loud or share something with the channel. Do not use any @ mentions."
        note = (f"[Idle moment, not a message from anyone] The chat has been quiet for "
                f"{int(idle // 60)} minutes and you decided to say something. {goal} "
                "Keep it short and natural, and don't repeat earlier topics.")

        earlier = list(m.pending_messages.get(channel_id, []))
        prompt = "\n\n".join(earlier + [note])
        async with m.llm_lock:
            reply, sources = await asyncio.to_thread(
                m.generate_reply, list(m.global_history), prompt,
                self.presence_text(channel_id))
            # someone spoke while this was being written: drop it
            if not reply or self.last_activity.get(channel_id) != last:
                return

            await channel.send(m.format_reply(reply, sources), allowed_mentions=m.NO_PINGS)
            self.starts += 1
            m.global_history.extend([{"role": "user", "content": prompt},
                                     {"role": "assistant", "content": reply}])
            m.trim_history(m.global_history, m.MAX_GLOBAL_TURNS)
            m.save_history()

        if earlier:  # these have now been shown to the model
            waiting = m.pending_messages.get(channel_id, [])
            m.pending_messages[channel_id] = [x for x in waiting if x not in earlier]
            m.save_pending()
