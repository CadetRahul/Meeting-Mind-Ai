import logging
import urllib.parse
from datetime import datetime

logger = logging.getLogger("meetingmind.email")


class EmailAgent:
    """Generates professional executive meeting follow-up email drafts.
    
    Provides:
      - Subject line and plain-text body
      - Styled HTML email template
      - Direct mailto link (one-click client draft)
      - Hooks for Gmail API / Google Workspace MCP integration
    """

    def generate_draft(self, analysis: dict, filename: str = "Meeting", speakers: list[dict] = None) -> dict:
        date_str = datetime.now().strftime("%B %d, %Y")
        clean_name = filename.rsplit(".", 1)[0].replace("_", " ").replace("-", " ").title()
        subject = f"[Meeting Minutes] {clean_name} - Summary & Action Items"

        summary = analysis.get("summary", "")
        detailed_summary = analysis.get("detailed_summary", "")
        key_points = analysis.get("key_points", [])
        action_items = analysis.get("action_items", [])
        speaker_contributions = analysis.get("speaker_contributions", [])
        speaker_names = [s.get("name") for s in (speakers or []) if s.get("name")]

        # Plain text generation
        plain_lines = [
            f"Meeting Minutes: {clean_name}",
            f"Date: {date_str}",
        ]
        if speaker_names:
            plain_lines.append(f"Participants: {', '.join(speaker_names)}")
        plain_lines.append("-" * 50)
        plain_lines.append("\nEXECUTIVE SUMMARY:")
        plain_lines.append(summary)

        if detailed_summary and detailed_summary != summary:
            plain_lines.append("\nDETAILED MINUTES:")
            plain_lines.append(detailed_summary)

        if key_points:
            plain_lines.append("\nKEY DECISIONS & HIGHLIGHTS:")
            for pt in key_points:
                plain_lines.append(f"  • {pt}")

        if speaker_contributions:
            plain_lines.append("\nPARTICIPANT CONTRIBUTIONS & UPDATES:")
            for sc in speaker_contributions:
                role = f" ({sc.get('role_or_perspective')})" if sc.get("role_or_perspective") else ""
                plain_lines.append(f"\n• {sc.get('speaker')}{role}:")
                for p in sc.get("key_points", []):
                    plain_lines.append(f"    - {p}")
                for cm in sc.get("commitments", []):
                    plain_lines.append(f"    - [Commitment] {cm}")

        if action_items:
            plain_lines.append("\nACTION ITEMS:")
            for it in action_items:
                owner = it.get("owner", "Not specified")
                deadline = it.get("deadline", "Not specified")
                priority = it.get("priority", "medium").upper()
                plain_lines.append(f"  • [{priority}] {it.get('task')} (Assignee: {owner} | Due: {deadline})")

        plain_lines.append("\nBest regards,\nMeetingMind Assistant")
        body_text = "\n".join(plain_lines)

        # HTML generation
        kp_html = "".join(f"<li>{pt}</li>" for pt in key_points)
        ai_rows = "".join(
            f"<tr>"
            f"<td style='padding: 8px 12px; border-bottom: 1px solid #e2e8f0;'><strong>{it.get('task')}</strong></td>"
            f"<td style='padding: 8px 12px; border-bottom: 1px solid #e2e8f0; color: #4a5568;'>{it.get('owner', 'Not specified')}</td>"
            f"<td style='padding: 8px 12px; border-bottom: 1px solid #e2e8f0; color: #4a5568;'>{it.get('deadline', 'Not specified')}</td>"
            f"<td style='padding: 8px 12px; border-bottom: 1px solid #e2e8f0;'><span style='background: #edf2f7; padding: 2px 8px; border-radius: 4px; font-size: 12px;'>{it.get('priority', 'medium').upper()}</span></td>"
            f"</tr>"
            for it in action_items
        )

        contrib_html = "".join(
            f"<div style='margin-bottom: 12px; padding: 10px 14px; background: #f8fafc; border-left: 3px solid #6366f1; border-radius: 4px;'>"
            f"<strong style='color: #4338ca;'>{sc.get('speaker')}</strong>"
            f"<span style='color: #64748b; font-size: 12px; margin-left: 8px;'>{sc.get('role_or_perspective', '')}</span>"
            f"<ul style='margin: 6px 0 0; padding-left: 18px; font-size: 13.5px; color: #334155;'>"
            + "".join(f"<li>{pt}</li>" for pt in sc.get("key_points", []))
            + "".join(f"<li style='color: #b45309;'>⚡ {cm}</li>" for cm in sc.get("commitments", []))
            + "</ul></div>"
            for sc in speaker_contributions
        )

        body_html = f"""
        <div style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; max-width: 640px; margin: auto; padding: 24px; color: #1a202c; line-height: 1.6;">
            <h2 style="color: #2b6cb0; margin-bottom: 4px;">Meeting Minutes: {clean_name}</h2>
            <p style="color: #718096; font-size: 14px; margin-top: 0;">Date: {date_str} {f'· Participants: {", ".join(speaker_names)}' if speaker_names else ''}</p>
            
            <div style="background: #ebf8ff; border-left: 4px solid #3182ce; padding: 12px 16px; margin: 20px 0; border-radius: 4px;">
                <h4 style="margin: 0 0 6px 0; color: #2b6cb0;">Executive Summary</h4>
                <p style="margin: 0; font-size: 15px;">{summary}</p>
            </div>

            {f'<div style="margin: 20px 0;"><h4 style="color: #2d3748; margin-bottom: 8px;">Detailed Discussion</h4><p style="font-size: 14px; color: #4a5568;">{detailed_summary}</p></div>' if detailed_summary and detailed_summary != summary else ''}

            {f'<div style="margin: 20px 0;"><h4 style="color: #2d3748; margin-bottom: 8px;">Key Decisions & Highlights</h4><ul style="margin: 0; padding-left: 20px; font-size: 14px;">{kp_html}</ul></div>' if kp_html else ''}

            {f'<div style="margin: 20px 0;"><h4 style="color: #2d3748; margin-bottom: 10px;">Participant Contributions & Discussion Points</h4>{contrib_html}</div>' if contrib_html else ''}

            {f'<div style="margin: 24px 0;"><h4 style="color: #2d3748; margin-bottom: 10px;">Action Items</h4><table style="width: 100%; border-collapse: collapse; font-size: 13px; text-align: left;"><thead style="background: #f7fafc;"><tr><th style="padding: 8px 12px; border-bottom: 2px solid #cbd5e0;">Task</th><th style="padding: 8px 12px; border-bottom: 2px solid #cbd5e0;">Assignee</th><th style="padding: 8px 12px; border-bottom: 2px solid #cbd5e0;">Deadline</th><th style="padding: 8px 12px; border-bottom: 2px solid #cbd5e0;">Priority</th></tr></thead><tbody>{ai_rows}</tbody></table></div>' if ai_rows else ''}

            <p style="font-size: 12px; color: #a0aec0; margin-top: 32px; border-top: 1px solid #e2e8f0; padding-top: 12px;">Generated automatically by MeetingMind AI</p>
        </div>
        """

        mailto_params = urllib.parse.urlencode({
            "subject": subject,
            "body": body_text,
        })
        mailto_url = f"mailto:?{mailto_params}"

        return {
            "subject": subject,
            "body_text": body_text,
            "body_html": body_html,
            "mailto_url": mailto_url,
        }

    def draft_in_gmail_api(self, draft_dict: dict, credentials=None):
        """Connector method for Google Gmail API / MCP tool."""
        logger.info("Ready to draft email in Gmail: %s", draft_dict.get("subject"))
        return {"status": "ready", "draft": draft_dict}
