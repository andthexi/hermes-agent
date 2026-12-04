import contextlib


def follow_resume_tip(ctx, row_of):
    if not ctx.found or ctx.lazy or ctx.exact:
        return
    tip = ctx.target
    with contextlib.suppress(Exception):
        from bots.roster_probe import BOT_CHAT_TITLE

        if (ctx.found.get("title") or "").strip() == BOT_CHAT_TITLE:
            tip = ctx.persistence.lineage.tip(ctx.target) or ctx.target
        else:
            tip = ctx.persistence.lineage.resolve_resume_target(ctx.target)
    if tip and tip != ctx.target:
        ctx.target = tip
        ctx.found = row_of(ctx.persistence.sessions.get(ctx.target)) or ctx.found
