"""Remote monitoring support for experimaestro

A remote workspace is read through a
:class:`~experimaestro.scheduler.remote.client.RemoteStateProviderClient`,
which sends JSON-RPC requests to a
:class:`~experimaestro.scheduler.remote.server.StateProviderServer` running
next to the workspace, through a transport (SSH, see
:mod:`~experimaestro.scheduler.remote.transport`).

The requests are the methods of the state providers declared with
:func:`~experimaestro.scheduler.remote.remote_method.remote`: the server and
the client are generated from these declarations.

Usage::

    # On the remote host (run through SSH):
    #   experimaestro experiments --workdir PATH monitor-server

    # On the local host:
    from experimaestro.scheduler.remote.client import SSHStateProviderClient
    client = SSHStateProviderClient(host="server", remote_workspace="/path")
    client.connect()
    experiments = client.get_experiments()

The submodules are not imported here: the state providers import
:mod:`~experimaestro.scheduler.remote.remote_method`.
"""
