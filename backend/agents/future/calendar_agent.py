import logging
import os
import urllib.parse
from datetime import datetime, timedelta

logger = logging.getLogger("meetingmind.calendar")


class CalendarAgent:
    """Creates Google Calendar events and holds from meeting action items.
    
    Provides:
      - Direct Google Calendar template URLs (one-click browser add)
      - iCalendar (.ics) format generation
      - Extensible methods for Google Calendar API / MCP tool calls
    """

    def generate_events(self, action_items: list[dict], meeting_title: str = "Meeting Follow-up") -> list[dict]:
        """Converts extracted action items into actionable calendar event structures."""
        events = []
        now = datetime.now()

        for idx, item in enumerate(action_items or []):
            task = item.get("task", "").strip()
            if not task:
                continue

            owner = item.get("owner", "Not specified")
            deadline = item.get("deadline", "Not specified")
            priority = item.get("priority", "medium").upper()
            evidence = item.get("evidence", "")

            title = f"[{priority}] {task}"
            description = (
                f"Action Item from {meeting_title}\n\n"
                f"Task: {task}\n"
                f"Assignee / Owner: {owner}\n"
                f"Stated Deadline: {deadline}\n"
                f"Priority: {priority}\n"
            )
            if evidence:
                description += f"Reference Context: \"{evidence}\"\n"

            # Estimate default date for the calendar hold (default to +2 business days or deadline mention)
            event_date = self._estimate_date(deadline, now)
            start_iso = event_date.strftime("%Y%m%dT090000Z")
            end_iso = event_date.strftime("%Y%m%dT100000Z")

            # Google Calendar Web URL (direct 1-click add)
            params = {
                "action": "TEMPLATE",
                "text": title,
                "details": description,
                "dates": f"{start_iso}/{end_iso}",
            }
            gcal_url = f"https://calendar.google.com/calendar/render?{urllib.parse.urlencode(params)}"

            events.append({
                "id": f"evt-{idx + 1}",
                "task": task,
                "owner": owner,
                "deadline": deadline,
                "priority": priority.lower(),
                "title": title,
                "description": description,
                "start_time": event_date.strftime("%Y-%m-%d 09:00"),
                "end_time": event_date.strftime("%Y-%m-%d 10:00"),
                "google_calendar_url": gcal_url,
                "ics_content": self._generate_ics(title, description, event_date),
            })

        return events

    def create_via_google_api(self, event_dict: dict, credentials=None):
        """Placeholder / connector for Google Calendar API service or MCP tool."""
        # Ready for integration with google-api-python-client or Google Workspace MCP
        logger.info("Ready to sync event with Google Calendar API: %s", event_dict.get("title"))
        return {"status": "ready", "event": event_dict}

    @staticmethod
    def _estimate_date(deadline_text: str, base_time: datetime) -> datetime:
        dl = deadline_text.lower().strip()
        if "tomorrow" in dl:
            return base_time + timedelta(days=1)
        if "friday" in dl:
            days_ahead = (4 - base_time.weekday() + 7) % 7 or 7
            return base_time + timedelta(days=days_ahead)
        if "monday" in dl:
            days_ahead = (0 - base_time.weekday() + 7) % 7 or 7
            return base_time + timedelta(days=days_ahead)
        if "next week" in dl:
            return base_time + timedelta(days=7)
        if "end of week" in dl or "eow" in dl:
            days_ahead = (4 - base_time.weekday() + 7) % 7 or 5
            return base_time + timedelta(days=days_ahead)
        # Default: 2 business days from now
        return base_time + timedelta(days=2)

    @staticmethod
    def _generate_ics(summary: str, description: str, dt: datetime) -> str:
        dt_stamp = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
        dt_start = dt.strftime("%Y%m%dT090000Z")
        dt_end = dt.strftime("%Y%m%dT100000Z")
        clean_desc = description.replace("\n", "\\n")
        return (
            "BEGIN:VCALENDAR\r\n"
            "VERSION:2.0\r\n"
            "PRODID:-//MeetingMind AI//Meeting Follow-up//EN\r\n"
            "BEGIN:VEVENT\r\n"
            f"UID:{dt_stamp}-{abs(hash(summary))}@meetingmind.ai\r\n"
            f"DTSTAMP:{dt_stamp}\r\n"
            f"DTSTART:{dt_start}\r\n"
            f"DTEND:{dt_end}\r\n"
            f"SUMMARY:{summary}\r\n"
            f"DESCRIPTION:{clean_desc}\r\n"
            "STATUS:CONFIRMED\r\n"
            "END:VEVENT\r\n"
            "END:VCALENDAR\r\n"
        )
