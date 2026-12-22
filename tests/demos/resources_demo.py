"""Connect existing credentials, mailbox and phone number to a local agent.

Run: python tests/demos/resources_demo.py
Needs: Mobilerun login, existing resource IDs, a connected device and local agent setup.
Cost: local model tokens and connected cloud resources may cost money.
"""

import asyncio
from contextlib import AsyncExitStack

from mobilerun_core import AsyncMobilerun

from mobilerun_agents import LocalAgentOperator

# --- Change these ---
DEVICE_ID = "your-device-id"
CREDENTIAL_PACKAGE = "com.example.app"
MAILBOX_ID = "your-mailbox-id"
PHONE_NUMBER_ID = "your-phone-number-id"
CONFIRM_CHARGES = False


async def main():
    # 1. Local agent runs can consume paid model tokens.
    if not CONFIRM_CHARGES:
        raise SystemExit("Set CONFIRM_CHARGES = True to run the agent.")

    async with AsyncMobilerun() as run, AsyncExitStack() as cleanup:
        # 2. Borrow existing resources. Closing handles does not delete them.
        credentials = await run.credentials.connect(CREDENTIAL_PACKAGE)
        cleanup.push_async_callback(credentials.aclose)
        mailbox = await run.mailboxes.connect(MAILBOX_ID)
        cleanup.push_async_callback(mailbox.aclose)
        phone = await run.phone_numbers.connect(PHONE_NUMBER_ID)
        cleanup.push_async_callback(phone.aclose)
        device = await run.devices.connect(DEVICE_ID)
        cleanup.push_async_callback(device.aclose)

        # 3. The caller owns all handles; the operator only borrows them.
        operator = LocalAgentOperator(resources=[credentials, mailbox.wait_for_otp, phone])
        # The mailbox grant only waits for an OTP; it cannot list email history.
        # SMS tools can read inbound messages and codes, but cannot send outbound SMS.
        result = await operator.do(
            device,
            "Sign in using the saved credentials and the verification code received by email or SMS.",
            max_steps=20,
        )
        # Do not print the answer: it may contain a code or private screen content.
        print(f"Completed: {result.success}; steps: {result.steps}")


asyncio.run(main())
