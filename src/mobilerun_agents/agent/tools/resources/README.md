# Resource tools

**Purpose:** Compile selected resource operations into local agent tools.

**What belongs here / what doesn't:** This package handles schemas, projections,
and guarded dispatch. Core owns the underlying operations and handle lifetime.

**Contents:**

| File | Role |
| --- | --- |
| `__init__.py` | Resource tool exports. |
| `base.py` | Interface compilation and family contract. |
| `mailbox.py`, `phone_number.py` | Safe email and SMS metadata projections. |
| `credentials.py` | Public credential metadata and scoped secret typing. |
| `proxy.py` | Proxy apply and cached account status. |
| `tool.py`, `toolset.py` | Validated invocation, named bindings and dispatch authorization. |

**Examples:** Local operators borrow resources. Pass a whole handle to grant all allowed
operations, or pass bound methods to grant only the operations the task needs:

```python
operator = LocalAgentOperator(resources=[mailbox.wait_for_otp, phone_number, credentials])
```

A mailbox defaults to `email`; `{"work": mailbox.wait_for_otp}` offers only
`work.wait_for_otp` (model alias `work__wait_for_otp`). Whole mailbox handles can
also list email metadata if they support history. SMS history omits bodies.
Mailbox and SMS outbound send, cleanup, delete and upload are never exposed.
Credentials expose only `vault.list` and `vault.type_secret`; lookup and vault
mutations cannot be granted. Typing uses core's `type_secret` and returns no
value. Verification codes sent to the model can appear in live workflow state.
Whole proxy handles can apply the selected proxy and read its cached account
status. Clearing the device's proxy is a host operation, not a resource grant.

## Custom resources

Register the `Resource` subclass and a `ResourceTools` subclass with a `family`
prefix and, optionally, public `context()`. Do not implement `tools()`.

```python
class Inventory(Resource):
    id = None

    async def count(self, aisle: str) -> int:
        """Count items in an aisle."""
        return self.counts[aisle]


class InventoryTools(ResourceTools[Inventory]):
    family = "inventory"


registry = ToolRegistry.default().with_tools(Inventory, InventoryTools)
operator = LocalAgentOperator(resources=[inventory.count], registry=registry)
```

Installed packages can export `(Inventory, InventoryTools)` under the
`mobilerun_agents.resource_tools` entry-point group. The registry uses the most
specific registered interface for both handle and method grants and rejects
ambiguous matches. Built-ins use core family interfaces; implementation-only
methods are not exposed unless explicitly projected by a built-in family.

Declare public async instance methods with typed JSON-scalar inputs and a
public, JSON-serializable return type. `AsyncDevice` parameters are injected from
the local run. Non-scalar inputs with defaults are omitted from the tool and
keep their Python defaults; required non-scalar inputs fail binding. Resource
implementations are trusted host code: never annotate or return private values
as public data.

**Depends on / used by:** Core provides handles and operations. See the
[operators guide](../../operators/README.md) for ownership and hosted limits.
