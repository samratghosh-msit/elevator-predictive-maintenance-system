
from pathlib import Path

from src.ticket_manager import get_all_tickets

tickets = get_all_tickets()

ticket = next(
    (
        t for t in tickets
        if t["ticket_code"] == "ELV-00001"
    ),
    None
)

if ticket is None:
    print("Ticket not found.")
    raise SystemExit

print("\n========== PHOTO VERIFICATION ==========")

print("Ticket:", ticket["ticket_code"])
print("Elevator:", ticket["elevator_id"])

photo_path = ticket.get("photo_path", "")

if not photo_path:
    print("No photograph is associated with this ticket.")

else:

    photo = Path(photo_path)

    print("Stored photo path:", photo)

    print("File exists:", photo.exists())

    if photo.exists():

        print("File size:", photo.stat().st_size, "bytes")

        print("PHOTO SUCCESSFULLY ASSOCIATED WITH TICKET!")

print("\n========================================")
