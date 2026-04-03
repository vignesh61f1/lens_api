from fastapi import Request

def get_models(request: Request):
    return request.app.state.models

def get_db(request: Request):
    return request.app.state.db

def get_searcher(request: Request):
    return request.app.state.searcher
